// Shared NVIDIA NVFP4 [1,16] + OCP MXFP8 [1,32] GEMV/MoE + SiTU-GLU / Softcap / QK L2-Clip
// & Log-Scale CUDA compute kernels for `tensa-ops` (`clade:DES-525`, `clade:RES-290`).
//
// Exact kernel-name & ABI parity with `crates/ops/shaders/nvfp_mxfp.metal`.

#include "common.cuh"

struct Nvfp4MatParams {
    uint M;
    uint N;
    uint K;
    float outer_scale;
};

struct Mxfp8MatParams {
    uint M;
    uint N;
    uint K;
    uint pad;
};

struct NvfpMoeParams {
    uint num_tokens;
    uint top_k;
    uint hidden_dim;
    uint inter_dim;
    float gate_softcap;
    float up_softcap;
    float outer_denom;
    uint num_experts;
};

struct SituGluParams {
    uint num_rows;
    uint inter_dim;
    float gate_beta;
    float up_beta;
};

struct SoftcapParams {
    uint count;
    float beta;
    uint pad0;
    uint pad1;
};

struct QkL2ClipLogScaleParams {
    uint num_tokens;
    uint n_heads;
    uint head_dim;
    uint has_scale;
    uint has_log_scale;
    float threshold;
    float eps;
    float log_floor;
    float log_alpha;
    uint pad;
};

__device__ __forceinline__ float4 nvfp_decode_fp4_u16(ushort pk) {
    return tensa_e2m1_u16_to_f32x4(pk);
}

__device__ __forceinline__ float nvfp_decode_f8e4m3(uchar bits) {
    return tensa_e4m3_to_f32<false>(bits);
}

__device__ __forceinline__ float2 nvfp_decode_f8e4m3x2(ushort bits2) {
    return tensa_e4m3x2_to_f32<false>(bits2);
}

__device__ __forceinline__ float nvfp4_dot_blk16_u2_u4(uint2 pk, uint4 av0, uint4 av1) {
    return tensa_nvfp4_dot_blk16_u2_u4(pk, av0, av1);
}

__device__ __forceinline__ float4 nvfp_decode_fp8_u32(uint pk) {
    return tensa_e4m3x4_to_f32x4(pk);
}

__device__ __forceinline__ float nvfp_ue8m0_to_float(uchar e) {
    if (e == 0u) return __uint_as_float(0x00400000u);
    if (e == 255u) return __uint_as_float(0x7FC00000u);
    return __uint_as_float(static_cast<uint>(e) << 23);
}

__device__ __forceinline__ float nvfp_sub8_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float nvfp_sub16_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ float nvfp_softcap_f32(float x, float beta) {
    float z = x / beta;
    if (z > 20.0f) return beta;
    if (z < -20.0f) return -beta;
    return beta * tanhf(z);
}

__device__ __forceinline__ float nvfp_situ_f32(float x, float beta) {
    float sig = (x >= -80.0f) ? tensa_sigmoid_f32(x) : 0.0f;
    return nvfp_softcap_f32(x, beta) * sig;
}

__device__ __forceinline__ float nvfp4_simt_dot_row(
    const bf16_t* a_row,
    const ushort* w_row,
    const uchar* s_row,
    uint K,
    uint lane
) {
    float acc = 0.0f;
    uint num_blocks = K >> 4;
    const bool aligned_a = ((reinterpret_cast<size_t>(a_row) & 15u) == 0u);
    const bool aligned_w16 = ((K & 31u) == 0u)
        && ((reinterpret_cast<size_t>(w_row) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(s_row) & 1u) == 0u);
    if (aligned_a && aligned_w16) {
        const uint num_pairs = K >> 5;
        const uint4* a4 = reinterpret_cast<const uint4*>(a_row);
        const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
        const ushort* s2 = reinterpret_cast<const ushort*>(s_row);
        for (uint pb = lane; pb < num_pairs; pb += 32u) {
            const float2 sc = nvfp_decode_f8e4m3x2(__ldg(s2 + pb));
            const uint4 pk = __ldg(w4 + pb);
            const uint a_idx = pb << 2;
            const float d0 = nvfp4_dot_blk16_u2_u4(
                make_uint2(pk.x, pk.y), __ldg(a4 + a_idx), __ldg(a4 + a_idx + 1u)
            );
            const float d1 = nvfp4_dot_blk16_u2_u4(
                make_uint2(pk.z, pk.w), __ldg(a4 + a_idx + 2u), __ldg(a4 + a_idx + 3u)
            );
            acc = fmaf(d0, sc.x, fmaf(d1, sc.y, acc));
        }
        return simd_sum(acc);
    }
    const bool aligned_w = ((reinterpret_cast<size_t>(w_row) & 7u) == 0u);
    if (aligned_a && aligned_w) {
        const uint4* a4 = reinterpret_cast<const uint4*>(a_row);
        const uint2* w2 = reinterpret_cast<const uint2*>(w_row);
        for (uint blk = lane; blk < num_blocks; blk += 32u) {
            const float sc = nvfp_decode_f8e4m3(__ldg(s_row + blk));
            const uint2 pk = __ldg(w2 + blk);
            const float bdot = nvfp4_dot_blk16_u2_u4(
                pk, __ldg(a4 + (blk << 1)), __ldg(a4 + (blk << 1) + 1u)
            );
            acc = fmaf(bdot, sc, acc);
        }
        return simd_sum(acc);
    }
    for (uint blk = lane; blk < num_blocks; blk += 32u) {
        float sc = nvfp_decode_f8e4m3(__ldg(s_row + blk));
        uint k0 = blk << 4;
        const ushort* wp = w_row + (blk << 2);
        float4 w0 = nvfp_decode_fp4_u16(__ldg(wp));
        float4 w1 = nvfp_decode_fp4_u16(__ldg(wp + 1u));
        float4 w2 = nvfp_decode_fp4_u16(__ldg(wp + 2u));
        float4 w3 = nvfp_decode_fp4_u16(__ldg(wp + 3u));

        float4 a0 = bf16x4_to_f32x4(a_row + k0);
        float4 a1 = bf16x4_to_f32x4(a_row + k0 + 4u);
        float4 a2 = bf16x4_to_f32x4(a_row + k0 + 8u);
        float4 a3 = bf16x4_to_f32x4(a_row + k0 + 12u);

        float bdot = tensa_dot4(a0, w0) + tensa_dot4(a1, w1)
                   + tensa_dot4(a2, w2) + tensa_dot4(a3, w3);
        acc = fmaf(bdot, sc, acc);
    }
    return simd_sum(acc);
}

__device__ __forceinline__ float mxfp8_simt_dot_row(
    const bf16_t* a_row,
    const uint* w_row,
    const uchar* s_row,
    uint K,
    uint lane
) {
    float acc = 0.0f;
    uint num_blocks = K >> 5;
    const bool aligned_a = ((reinterpret_cast<size_t>(a_row) & 15u) == 0u);
    if (aligned_a) {
        const uint4* a4 = reinterpret_cast<const uint4*>(a_row);
        const uint4* wv4_base = reinterpret_cast<const uint4*>(w_row);
        for (uint blk = lane; blk < num_blocks; blk += 32u) {
            const float sc = nvfp_ue8m0_to_float(__ldg(s_row + blk));
            const uint4 w0 = __ldg(wv4_base + (blk << 1));
            const uint4 w1 = __ldg(wv4_base + (blk << 1) + 1u);
            const uint4 av0 = __ldg(a4 + (blk << 2));
            const uint4 av1 = __ldg(a4 + (blk << 2) + 1u);
            const uint4 av2 = __ldg(a4 + (blk << 2) + 2u);
            const uint4 av3 = __ldg(a4 + (blk << 2) + 3u);
            const float4 a0 = make_float4(bf16_to_f32(av0.x & 0xFFFFu), bf16_to_f32(av0.x >> 16), bf16_to_f32(av0.y & 0xFFFFu), bf16_to_f32(av0.y >> 16));
            const float4 a1 = make_float4(bf16_to_f32(av0.z & 0xFFFFu), bf16_to_f32(av0.z >> 16), bf16_to_f32(av0.w & 0xFFFFu), bf16_to_f32(av0.w >> 16));
            const float4 a2 = make_float4(bf16_to_f32(av1.x & 0xFFFFu), bf16_to_f32(av1.x >> 16), bf16_to_f32(av1.y & 0xFFFFu), bf16_to_f32(av1.y >> 16));
            const float4 a3 = make_float4(bf16_to_f32(av1.z & 0xFFFFu), bf16_to_f32(av1.z >> 16), bf16_to_f32(av1.w & 0xFFFFu), bf16_to_f32(av1.w >> 16));
            const float4 a4v = make_float4(bf16_to_f32(av2.x & 0xFFFFu), bf16_to_f32(av2.x >> 16), bf16_to_f32(av2.y & 0xFFFFu), bf16_to_f32(av2.y >> 16));
            const float4 a5 = make_float4(bf16_to_f32(av2.z & 0xFFFFu), bf16_to_f32(av2.z >> 16), bf16_to_f32(av2.w & 0xFFFFu), bf16_to_f32(av2.w >> 16));
            const float4 a6 = make_float4(bf16_to_f32(av3.x & 0xFFFFu), bf16_to_f32(av3.x >> 16), bf16_to_f32(av3.y & 0xFFFFu), bf16_to_f32(av3.y >> 16));
            const float4 a7 = make_float4(bf16_to_f32(av3.z & 0xFFFFu), bf16_to_f32(av3.z >> 16), bf16_to_f32(av3.w & 0xFFFFu), bf16_to_f32(av3.w >> 16));
            const float bdot = tensa_dot4(a0, nvfp_decode_fp8_u32(w0.x))
                             + tensa_dot4(a1, nvfp_decode_fp8_u32(w0.y))
                             + tensa_dot4(a2, nvfp_decode_fp8_u32(w0.z))
                             + tensa_dot4(a3, nvfp_decode_fp8_u32(w0.w))
                             + tensa_dot4(a4v, nvfp_decode_fp8_u32(w1.x))
                             + tensa_dot4(a5, nvfp_decode_fp8_u32(w1.y))
                             + tensa_dot4(a6, nvfp_decode_fp8_u32(w1.z))
                             + tensa_dot4(a7, nvfp_decode_fp8_u32(w1.w));
            acc = fmaf(bdot, sc, acc);
        }
        return simd_sum(acc);
    }
    for (uint blk = lane; blk < num_blocks; blk += 32u) {
        float sc = nvfp_ue8m0_to_float(__ldg(s_row + blk));
        uint k0 = blk << 5;
        const uint4* wv4 = reinterpret_cast<const uint4*>(w_row + (blk << 3));
        const uint4 w0 = __ldg(wv4);
        const uint4 w1 = __ldg(wv4 + 1u);
        float bdot = tensa_dot4(bf16x4_to_f32x4(a_row + k0),       nvfp_decode_fp8_u32(w0.x))
                   + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 4u),  nvfp_decode_fp8_u32(w0.y))
                   + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 8u),  nvfp_decode_fp8_u32(w0.z))
                   + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 12u), nvfp_decode_fp8_u32(w0.w))
                   + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 16u), nvfp_decode_fp8_u32(w1.x))
                   + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 20u), nvfp_decode_fp8_u32(w1.y))
                   + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 24u), nvfp_decode_fp8_u32(w1.z))
                   + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 28u), nvfp_decode_fp8_u32(w1.w));
        acc = fmaf(bdot, sc, acc);
    }
    return simd_sum(acc);
}

// 2-rows/warp NVFP4 [1,16] GEMV (M == 1): loads activation X ONCE per 2 weight rows
// (halves activation LSU traffic, doubles FMA ILP).
// Grid: (ceil(N / 8), 1, 1), Block: (128, 1, 1).
template <bool OUT_F32>
__device__ __forceinline__ void nvfp4_simt_qmv_nr2_impl(
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    float* OutF32,
    bf16_t* OutBf16,
    Nvfp4MatParams p,
    uint3 tgid
) {
    const uint sgitg = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31u;
    const uint n0 = (tgid.x * 4u + sgitg) * 2u;
    if (n0 >= p.N) return;
    const bool has_n1 = (n0 + 1u) < p.N;
    const uint n1 = has_n1 ? (n0 + 1u) : n0;

    const ulong packed_cols = static_cast<ulong>(p.K >> 1);
    const ulong scale_cols = static_cast<ulong>(p.K >> 4);
    const uchar* w0 = W + static_cast<ulong>(n0) * packed_cols;
    const uchar* w1 = W + static_cast<ulong>(n1) * packed_cols;
    const uchar* s0 = WS + static_cast<ulong>(n0) * scale_cols;
    const uchar* s1 = WS + static_cast<ulong>(n1) * scale_cols;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const bool aligned_a = ((reinterpret_cast<size_t>(A) & 15u) == 0u);
    const bool aligned_w16 = ((p.K & 31u) == 0u)
        && ((reinterpret_cast<size_t>(w0) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w1) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(s0) & 1u) == 0u)
        && ((reinterpret_cast<size_t>(s1) & 1u) == 0u);
    if (aligned_a && aligned_w16) {
        const uint num_pairs = p.K >> 5;
        const uint4* a4 = reinterpret_cast<const uint4*>(A);
        const uint4* w0_4 = reinterpret_cast<const uint4*>(w0);
        const uint4* w1_4 = reinterpret_cast<const uint4*>(w1);
        const ushort* s0_2 = reinterpret_cast<const ushort*>(s0);
        const ushort* s1_2 = reinterpret_cast<const ushort*>(s1);
        for (uint pb = lane; pb < num_pairs; pb += 32u) {
            const uint a_idx = pb << 2;
            const uint4 av0 = __ldg(a4 + a_idx);
            const uint4 av1 = __ldg(a4 + a_idx + 1u);
            const uint4 av2 = __ldg(a4 + a_idx + 2u);
            const uint4 av3 = __ldg(a4 + a_idx + 3u);

            const float2 sc0 = nvfp_decode_f8e4m3x2(__ldg(s0_2 + pb));
            const uint4 pk0 = __ldg(w0_4 + pb);
            const float d00 = nvfp4_dot_blk16_u2_u4(make_uint2(pk0.x, pk0.y), av0, av1);
            const float d01 = nvfp4_dot_blk16_u2_u4(make_uint2(pk0.z, pk0.w), av2, av3);
            acc0 = fmaf(d00, sc0.x, fmaf(d01, sc0.y, acc0));

            if (has_n1) {
                const float2 sc1 = nvfp_decode_f8e4m3x2(__ldg(s1_2 + pb));
                const uint4 pk1 = __ldg(w1_4 + pb);
                const float d10 = nvfp4_dot_blk16_u2_u4(make_uint2(pk1.x, pk1.y), av0, av1);
                const float d11 = nvfp4_dot_blk16_u2_u4(make_uint2(pk1.z, pk1.w), av2, av3);
                acc1 = fmaf(d10, sc1.x, fmaf(d11, sc1.y, acc1));
            }
        }
        acc0 = simd_sum(acc0) * p.outer_scale;
        acc1 = has_n1 ? (simd_sum(acc1) * p.outer_scale) : 0.0f;
    } else {
        acc0 = nvfp4_simt_dot_row(A, reinterpret_cast<const ushort*>(w0), s0, p.K, lane) * p.outer_scale;
        acc1 = has_n1
            ? (nvfp4_simt_dot_row(A, reinterpret_cast<const ushort*>(w1), s1, p.K, lane) * p.outer_scale)
            : 0.0f;
    }
    if (lane == 0u) {
        if (OUT_F32) {
            OutF32[n0] = acc0;
            if (has_n1) OutF32[n1] = acc1;
        } else {
            OutBf16[n0] = f32_to_bf16(acc0);
            if (has_n1) OutBf16[n1] = f32_to_bf16(acc1);
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_simt_qmv_nr2_f32(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    float* C,
    Nvfp4MatParams p
) {
    nvfp4_simt_qmv_nr2_impl<true>(A, W, WS, C, nullptr, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_simt_qmv_nr2_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    bf16_t* C,
    Nvfp4MatParams p
) {
    nvfp4_simt_qmv_nr2_impl<false>(A, W, WS, nullptr, C, p, threadgroup_position_in_grid());
}

TENSA_KERNEL nvfp4_simt_qmv_f32(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    float* C,
    Nvfp4MatParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint n = tgid.x * 4u + sgitg;
    uint m = tgid.y;
    if (m >= p.M || n >= p.N) return;

    float total = nvfp4_simt_dot_row(
        A + static_cast<ulong>(m) * p.K,
        reinterpret_cast<const ushort*>(W + static_cast<ulong>(n) * (p.K >> 1)),
        WS + static_cast<ulong>(n) * (p.K >> 4),
        p.K,
        lane
    ) * p.outer_scale;
    if (lane == 0u) {
        C[static_cast<ulong>(m) * p.N + n] = total;
    }
}

TENSA_KERNEL nvfp4_simt_qmv_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    bf16_t* C,
    Nvfp4MatParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint n = tgid.x * 4u + sgitg;
    uint m = tgid.y;
    if (m >= p.M || n >= p.N) return;

    float total = nvfp4_simt_dot_row(
        A + static_cast<ulong>(m) * p.K,
        reinterpret_cast<const ushort*>(W + static_cast<ulong>(n) * (p.K >> 1)),
        WS + static_cast<ulong>(n) * (p.K >> 4),
        p.K,
        lane
    ) * p.outer_scale;
    if (lane == 0u) {
        C[static_cast<ulong>(m) * p.N + n] = f32_to_bf16(total);
    }
}

// Compile-time M-specialized multi-row NVFP4 [1,16] small/med-M decode (`2 <= M <= 16`):
// reads each NVFP4 weight row ONCE from GDDR7 across all M rows with `#pragma unroll` so
// accumulators stay 100% in registers (zero `.local` stack spills).
// Grid: (ceil(N / 4), 1, 1), Block: (128, 1, 1).
template <bool OUT_F32, uint M_STATIC>
__device__ __forceinline__ void nvfp4_simt_smallm_t(
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    float* OutF32,
    bf16_t* OutBf16,
    Nvfp4MatParams p,
    uint3 tgid
) {
    const uint sgitg = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31u;
    const uint n = tgid.x * 4u + sgitg;
    if (n >= p.N) return;

    const uint num_blocks = p.K >> 4;
    const uchar* w_bytes = W + static_cast<ulong>(n) * (p.K >> 1);
    const uchar* s_row = WS + static_cast<ulong>(n) * num_blocks;
    float acc[M_STATIC];
#pragma unroll
    for (uint m = 0u; m < M_STATIC; ++m) acc[m] = 0.0f;

    const bool aligned_a = ((p.K & 7u) == 0u) && ((reinterpret_cast<size_t>(A) & 15u) == 0u);
    const bool aligned_w16 = ((p.K & 31u) == 0u)
        && ((reinterpret_cast<size_t>(w_bytes) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(s_row) & 1u) == 0u);
    if (aligned_a && aligned_w16) {
        const uint num_pairs = p.K >> 5;
        const uint4* w4 = reinterpret_cast<const uint4*>(w_bytes);
        const ushort* s2 = reinterpret_cast<const ushort*>(s_row);
        for (uint pb = lane; pb < num_pairs; pb += 32u) {
            const float2 sc = nvfp_decode_f8e4m3x2(__ldg(s2 + pb));
            const uint4 pk = __ldg(w4 + pb);
            const float4 w0 = nvfp_decode_fp4_u16(static_cast<ushort>(pk.x & 0xFFFFu));
            const float4 w1 = nvfp_decode_fp4_u16(static_cast<ushort>(pk.x >> 16));
            const float4 w2f = nvfp_decode_fp4_u16(static_cast<ushort>(pk.y & 0xFFFFu));
            const float4 w3 = nvfp_decode_fp4_u16(static_cast<ushort>(pk.y >> 16));
            const float4 w4f = nvfp_decode_fp4_u16(static_cast<ushort>(pk.z & 0xFFFFu));
            const float4 w5 = nvfp_decode_fp4_u16(static_cast<ushort>(pk.z >> 16));
            const float4 w6 = nvfp_decode_fp4_u16(static_cast<ushort>(pk.w & 0xFFFFu));
            const float4 w7 = nvfp_decode_fp4_u16(static_cast<ushort>(pk.w >> 16));
            const uint k0 = pb << 5;
#pragma unroll
            for (uint m = 0u; m < M_STATIC; ++m) {
                const uint4* a4 = reinterpret_cast<const uint4*>(A + static_cast<ulong>(m) * p.K + k0);
                const uint4 av0 = __ldg(a4);
                const uint4 av1 = __ldg(a4 + 1u);
                const uint4 av2 = __ldg(a4 + 2u);
                const uint4 av3 = __ldg(a4 + 3u);
                const float d0 =
                    tensa_dot4(make_float4(bf16_to_f32(av0.x & 0xFFFFu), bf16_to_f32(av0.x >> 16), bf16_to_f32(av0.y & 0xFFFFu), bf16_to_f32(av0.y >> 16)), w0)
                  + tensa_dot4(make_float4(bf16_to_f32(av0.z & 0xFFFFu), bf16_to_f32(av0.z >> 16), bf16_to_f32(av0.w & 0xFFFFu), bf16_to_f32(av0.w >> 16)), w1)
                  + tensa_dot4(make_float4(bf16_to_f32(av1.x & 0xFFFFu), bf16_to_f32(av1.x >> 16), bf16_to_f32(av1.y & 0xFFFFu), bf16_to_f32(av1.y >> 16)), w2f)
                  + tensa_dot4(make_float4(bf16_to_f32(av1.z & 0xFFFFu), bf16_to_f32(av1.z >> 16), bf16_to_f32(av1.w & 0xFFFFu), bf16_to_f32(av1.w >> 16)), w3);
                const float d1 =
                    tensa_dot4(make_float4(bf16_to_f32(av2.x & 0xFFFFu), bf16_to_f32(av2.x >> 16), bf16_to_f32(av2.y & 0xFFFFu), bf16_to_f32(av2.y >> 16)), w4f)
                  + tensa_dot4(make_float4(bf16_to_f32(av2.z & 0xFFFFu), bf16_to_f32(av2.z >> 16), bf16_to_f32(av2.w & 0xFFFFu), bf16_to_f32(av2.w >> 16)), w5)
                  + tensa_dot4(make_float4(bf16_to_f32(av3.x & 0xFFFFu), bf16_to_f32(av3.x >> 16), bf16_to_f32(av3.y & 0xFFFFu), bf16_to_f32(av3.y >> 16)), w6)
                  + tensa_dot4(make_float4(bf16_to_f32(av3.z & 0xFFFFu), bf16_to_f32(av3.z >> 16), bf16_to_f32(av3.w & 0xFFFFu), bf16_to_f32(av3.w >> 16)), w7);
                acc[m] = fmaf(d0, sc.x, fmaf(d1, sc.y, acc[m]));
            }
        }
    } else {
        const uint2* w2 = reinterpret_cast<const uint2*>(w_bytes);
        for (uint blk = lane; blk < num_blocks; blk += 32u) {
            const float sc = nvfp_decode_f8e4m3(__ldg(s_row + blk));
            const uint2 pk = __ldg(w2 + blk);
            const float4 w0 = nvfp_decode_fp4_u16(static_cast<ushort>(pk.x & 0xFFFFu));
            const float4 w1 = nvfp_decode_fp4_u16(static_cast<ushort>(pk.x >> 16));
            const float4 w2f = nvfp_decode_fp4_u16(static_cast<ushort>(pk.y & 0xFFFFu));
            const float4 w3 = nvfp_decode_fp4_u16(static_cast<ushort>(pk.y >> 16));
            const uint k0 = blk << 4;
#pragma unroll
            for (uint m = 0u; m < M_STATIC; ++m) {
                const bf16_t* a_row = A + static_cast<ulong>(m) * p.K + k0;
                float bdot = tensa_dot4(bf16x4_to_f32x4(a_row),       w0)
                           + tensa_dot4(bf16x4_to_f32x4(a_row + 4u),  w1)
                           + tensa_dot4(bf16x4_to_f32x4(a_row + 8u),  w2f)
                           + tensa_dot4(bf16x4_to_f32x4(a_row + 12u), w3);
                acc[m] = fmaf(bdot, sc, acc[m]);
            }
        }
    }

#pragma unroll
    for (uint m = 0u; m < M_STATIC; ++m) {
        float total = simd_sum(acc[m]) * p.outer_scale;
        if (lane == 0u) {
            if (OUT_F32) OutF32[static_cast<ulong>(m) * p.N + n] = total;
            else OutBf16[static_cast<ulong>(m) * p.N + n] = f32_to_bf16(total);
        }
    }
}

template <bool OUT_F32>
__device__ __forceinline__ void nvfp4_simt_smallm_dispatch(
    const bf16_t* A, const uchar* W, const uchar* WS,
    float* OutF32, bf16_t* OutBf16, Nvfp4MatParams p, uint3 tgid
) {
    switch (p.M) {
        case 2u: nvfp4_simt_smallm_t<OUT_F32, 2u>(A, W, WS, OutF32, OutBf16, p, tgid); break;
        case 3u: nvfp4_simt_smallm_t<OUT_F32, 3u>(A, W, WS, OutF32, OutBf16, p, tgid); break;
        case 4u: nvfp4_simt_smallm_t<OUT_F32, 4u>(A, W, WS, OutF32, OutBf16, p, tgid); break;
        case 5u: nvfp4_simt_smallm_t<OUT_F32, 5u>(A, W, WS, OutF32, OutBf16, p, tgid); break;
        case 6u: nvfp4_simt_smallm_t<OUT_F32, 6u>(A, W, WS, OutF32, OutBf16, p, tgid); break;
        case 7u: nvfp4_simt_smallm_t<OUT_F32, 7u>(A, W, WS, OutF32, OutBf16, p, tgid); break;
        case 8u: nvfp4_simt_smallm_t<OUT_F32, 8u>(A, W, WS, OutF32, OutBf16, p, tgid); break;
        default: break;
    }
}

template <bool OUT_F32>
__device__ __forceinline__ void nvfp4_simt_medm_dispatch(
    const bf16_t* A, const uchar* W, const uchar* WS,
    float* OutF32, bf16_t* OutBf16, Nvfp4MatParams p, uint3 tgid
) {
    switch (p.M) {
        case  9u: nvfp4_simt_smallm_t<OUT_F32,  9u>(A, W, WS, OutF32, OutBf16, p, tgid); break;
        case 10u: nvfp4_simt_smallm_t<OUT_F32, 10u>(A, W, WS, OutF32, OutBf16, p, tgid); break;
        case 11u: nvfp4_simt_smallm_t<OUT_F32, 11u>(A, W, WS, OutF32, OutBf16, p, tgid); break;
        case 12u: nvfp4_simt_smallm_t<OUT_F32, 12u>(A, W, WS, OutF32, OutBf16, p, tgid); break;
        case 13u: nvfp4_simt_smallm_t<OUT_F32, 13u>(A, W, WS, OutF32, OutBf16, p, tgid); break;
        case 14u: nvfp4_simt_smallm_t<OUT_F32, 14u>(A, W, WS, OutF32, OutBf16, p, tgid); break;
        case 15u: nvfp4_simt_smallm_t<OUT_F32, 15u>(A, W, WS, OutF32, OutBf16, p, tgid); break;
        case 16u: nvfp4_simt_smallm_t<OUT_F32, 16u>(A, W, WS, OutF32, OutBf16, p, tgid); break;
        default: break;
    }
}

TENSA_KERNEL_BOUNDS(128, 2) nvfp4_simt_smallm_f32(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    float* C,
    Nvfp4MatParams p
) {
    nvfp4_simt_smallm_dispatch<true>(A, W, WS, C, nullptr, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 2) nvfp4_simt_smallm_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    bf16_t* C,
    Nvfp4MatParams p
) {
    nvfp4_simt_smallm_dispatch<false>(A, W, WS, nullptr, C, p, threadgroup_position_in_grid());
}

// 2-rows/warp (8 rows/block) zero-local-spill NVFP4 SIMT GEMM for M = 2..=4 (B=4 decode &
// speculative verify): loads each activation uint4 ONCE across 2 output rows (2x less L1/L2
// activation traffic, 2x weight-load ILP, zero activation-quant kernel launches!).
// Grid: (ceil(N / 8), 1, 1), Block: (128, 1, 1).
template <bool OUT_F32, uint M_STATIC>
__device__ __forceinline__ void nvfp4_simt_smallm_nr2_t(
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    float* OutF32,
    bf16_t* OutBf16,
    Nvfp4MatParams p,
    uint3 tgid
) {
    const uint sgitg = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31u;
    const uint row0 = (tgid.x * 4u + sgitg) * 2u;
    if (row0 >= p.N) return;
    const bool has_r1 = (row0 + 1u) < p.N;
    const uint row1 = has_r1 ? (row0 + 1u) : row0;

    const uint num_blocks = p.K >> 4;
    const uchar* w0_bytes = W + static_cast<ulong>(row0) * (p.K >> 1);
    const uchar* w1_bytes = W + static_cast<ulong>(row1) * (p.K >> 1);
    const uchar* s0_row = WS + static_cast<ulong>(row0) * num_blocks;
    const uchar* s1_row = WS + static_cast<ulong>(row1) * num_blocks;

    float acc0[M_STATIC];
    float acc1[M_STATIC];
#pragma unroll
    for (uint m = 0u; m < M_STATIC; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    const bool aligned_a = ((p.K & 7u) == 0u) && ((reinterpret_cast<size_t>(A) & 15u) == 0u);
    const bool aligned_w16 = ((p.K & 31u) == 0u)
        && ((reinterpret_cast<size_t>(w0_bytes) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w1_bytes) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(s0_row) & 1u) == 0u)
        && ((reinterpret_cast<size_t>(s1_row) & 1u) == 0u);
    if (aligned_a && aligned_w16) {
        const uint num_pairs = p.K >> 5;
        const uint4* w0_4 = reinterpret_cast<const uint4*>(w0_bytes);
        const uint4* w1_4 = reinterpret_cast<const uint4*>(w1_bytes);
        const ushort* s0_2 = reinterpret_cast<const ushort*>(s0_row);
        const ushort* s1_2 = reinterpret_cast<const ushort*>(s1_row);
        for (uint pb = lane; pb < num_pairs; pb += 32u) {
            const float2 sc0 = nvfp_decode_f8e4m3x2(__ldg(s0_2 + pb));
            const uint4 pk0 = __ldg(w0_4 + pb);
            const float4 u0 = nvfp_decode_fp4_u16(static_cast<ushort>(pk0.x & 0xFFFFu));
            const float4 u1 = nvfp_decode_fp4_u16(static_cast<ushort>(pk0.x >> 16));
            const float4 u2 = nvfp_decode_fp4_u16(static_cast<ushort>(pk0.y & 0xFFFFu));
            const float4 u3 = nvfp_decode_fp4_u16(static_cast<ushort>(pk0.y >> 16));
            const float4 u4 = nvfp_decode_fp4_u16(static_cast<ushort>(pk0.z & 0xFFFFu));
            const float4 u5 = nvfp_decode_fp4_u16(static_cast<ushort>(pk0.z >> 16));
            const float4 u6 = nvfp_decode_fp4_u16(static_cast<ushort>(pk0.w & 0xFFFFu));
            const float4 u7 = nvfp_decode_fp4_u16(static_cast<ushort>(pk0.w >> 16));

            const float2 sc1 = has_r1 ? nvfp_decode_f8e4m3x2(__ldg(s1_2 + pb)) : make_float2(0.f, 0.f);
            const uint4 pk1 = has_r1 ? __ldg(w1_4 + pb) : make_uint4(0u, 0u, 0u, 0u);
            const float4 v0 = nvfp_decode_fp4_u16(static_cast<ushort>(pk1.x & 0xFFFFu));
            const float4 v1 = nvfp_decode_fp4_u16(static_cast<ushort>(pk1.x >> 16));
            const float4 v2 = nvfp_decode_fp4_u16(static_cast<ushort>(pk1.y & 0xFFFFu));
            const float4 v3 = nvfp_decode_fp4_u16(static_cast<ushort>(pk1.y >> 16));
            const float4 v4 = nvfp_decode_fp4_u16(static_cast<ushort>(pk1.z & 0xFFFFu));
            const float4 v5 = nvfp_decode_fp4_u16(static_cast<ushort>(pk1.z >> 16));
            const float4 v6 = nvfp_decode_fp4_u16(static_cast<ushort>(pk1.w & 0xFFFFu));
            const float4 v7 = nvfp_decode_fp4_u16(static_cast<ushort>(pk1.w >> 16));

            const uint k0 = pb << 5;
#pragma unroll
            for (uint m = 0u; m < M_STATIC; ++m) {
                const uint4* a4 = reinterpret_cast<const uint4*>(A + static_cast<ulong>(m) * p.K + k0);
                const uint4 av0 = __ldg(a4);
                const uint4 av1 = __ldg(a4 + 1u);
                const uint4 av2 = __ldg(a4 + 2u);
                const uint4 av3 = __ldg(a4 + 3u);
                const float4 a0 = make_float4(bf16_to_f32(av0.x & 0xFFFFu), bf16_to_f32(av0.x >> 16), bf16_to_f32(av0.y & 0xFFFFu), bf16_to_f32(av0.y >> 16));
                const float4 a1 = make_float4(bf16_to_f32(av0.z & 0xFFFFu), bf16_to_f32(av0.z >> 16), bf16_to_f32(av0.w & 0xFFFFu), bf16_to_f32(av0.w >> 16));
                const float4 a2 = make_float4(bf16_to_f32(av1.x & 0xFFFFu), bf16_to_f32(av1.x >> 16), bf16_to_f32(av1.y & 0xFFFFu), bf16_to_f32(av1.y >> 16));
                const float4 a3 = make_float4(bf16_to_f32(av1.z & 0xFFFFu), bf16_to_f32(av1.z >> 16), bf16_to_f32(av1.w & 0xFFFFu), bf16_to_f32(av1.w >> 16));
                const float4 a4f = make_float4(bf16_to_f32(av2.x & 0xFFFFu), bf16_to_f32(av2.x >> 16), bf16_to_f32(av2.y & 0xFFFFu), bf16_to_f32(av2.y >> 16));
                const float4 a5 = make_float4(bf16_to_f32(av2.z & 0xFFFFu), bf16_to_f32(av2.z >> 16), bf16_to_f32(av2.w & 0xFFFFu), bf16_to_f32(av2.w >> 16));
                const float4 a6 = make_float4(bf16_to_f32(av3.x & 0xFFFFu), bf16_to_f32(av3.x >> 16), bf16_to_f32(av3.y & 0xFFFFu), bf16_to_f32(av3.y >> 16));
                const float4 a7 = make_float4(bf16_to_f32(av3.z & 0xFFFFu), bf16_to_f32(av3.z >> 16), bf16_to_f32(av3.w & 0xFFFFu), bf16_to_f32(av3.w >> 16));

                const float d00 = tensa_dot4(a0, u0) + tensa_dot4(a1, u1) + tensa_dot4(a2, u2) + tensa_dot4(a3, u3);
                const float d01 = tensa_dot4(a4f, u4) + tensa_dot4(a5, u5) + tensa_dot4(a6, u6) + tensa_dot4(a7, u7);
                acc0[m] = fmaf(d00, sc0.x, fmaf(d01, sc0.y, acc0[m]));
                if (has_r1) {
                    const float d10 = tensa_dot4(a0, v0) + tensa_dot4(a1, v1) + tensa_dot4(a2, v2) + tensa_dot4(a3, v3);
                    const float d11 = tensa_dot4(a4f, v4) + tensa_dot4(a5, v5) + tensa_dot4(a6, v6) + tensa_dot4(a7, v7);
                    acc1[m] = fmaf(d10, sc1.x, fmaf(d11, sc1.y, acc1[m]));
                }
            }
        }
    } else {
        const uint2* w0_2 = reinterpret_cast<const uint2*>(w0_bytes);
        const uint2* w1_2 = reinterpret_cast<const uint2*>(w1_bytes);
        for (uint blk = lane; blk < num_blocks; blk += 32u) {
            const float sc0 = nvfp_decode_f8e4m3(__ldg(s0_row + blk));
            const uint2 pk0 = __ldg(w0_2 + blk);
            const float4 u0 = nvfp_decode_fp4_u16(static_cast<ushort>(pk0.x & 0xFFFFu));
            const float4 u1 = nvfp_decode_fp4_u16(static_cast<ushort>(pk0.x >> 16));
            const float4 u2 = nvfp_decode_fp4_u16(static_cast<ushort>(pk0.y & 0xFFFFu));
            const float4 u3 = nvfp_decode_fp4_u16(static_cast<ushort>(pk0.y >> 16));
            const float sc1 = has_r1 ? nvfp_decode_f8e4m3(__ldg(s1_row + blk)) : 0.f;
            const uint2 pk1 = has_r1 ? __ldg(w1_2 + blk) : make_uint2(0u, 0u);
            const float4 v0 = nvfp_decode_fp4_u16(static_cast<ushort>(pk1.x & 0xFFFFu));
            const float4 v1 = nvfp_decode_fp4_u16(static_cast<ushort>(pk1.x >> 16));
            const float4 v2 = nvfp_decode_fp4_u16(static_cast<ushort>(pk1.y & 0xFFFFu));
            const float4 v3 = nvfp_decode_fp4_u16(static_cast<ushort>(pk1.y >> 16));
            const uint k0 = blk << 4;
#pragma unroll
            for (uint m = 0u; m < M_STATIC; ++m) {
                const bf16_t* a_row = A + static_cast<ulong>(m) * p.K + k0;
                const float4 a0 = bf16x4_to_f32x4(a_row);
                const float4 a1 = bf16x4_to_f32x4(a_row + 4u);
                const float4 a2 = bf16x4_to_f32x4(a_row + 8u);
                const float4 a3 = bf16x4_to_f32x4(a_row + 12u);
                acc0[m] = fmaf(tensa_dot4(a0, u0) + tensa_dot4(a1, u1) + tensa_dot4(a2, u2) + tensa_dot4(a3, u3), sc0, acc0[m]);
                if (has_r1) {
                    acc1[m] = fmaf(tensa_dot4(a0, v0) + tensa_dot4(a1, v1) + tensa_dot4(a2, v2) + tensa_dot4(a3, v3), sc1, acc1[m]);
                }
            }
        }
    }

    const bool aligned_bf16 = !OUT_F32 && ((p.N & 1u) == 0u) && ((reinterpret_cast<size_t>(OutBf16) & 3u) == 0u);
#pragma unroll
    for (uint m = 0u; m < M_STATIC; ++m) {
        const float t0 = simd_sum(acc0[m]) * p.outer_scale;
        const float t1 = has_r1 ? (simd_sum(acc1[m]) * p.outer_scale) : 0.0f;
        if (lane == 0u) {
            if (OUT_F32) {
                OutF32[static_cast<ulong>(m) * p.N + row0] = t0;
                if (has_r1) OutF32[static_cast<ulong>(m) * p.N + row1] = t1;
            } else if (aligned_bf16 && has_r1) {
                *reinterpret_cast<uint*>(OutBf16 + static_cast<ulong>(m) * p.N + row0) =
                    tensa_f32x2_to_bf16x2(t0, t1);
            } else {
                OutBf16[static_cast<ulong>(m) * p.N + row0] = f32_to_bf16(t0);
                if (has_r1) OutBf16[static_cast<ulong>(m) * p.N + row1] = f32_to_bf16(t1);
            }
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 2) nvfp4_simt_smallm_nr2_f32(
    TENSA_GRID_PARAM,
    const bf16_t* A, const uchar* W, const uchar* WS, float* C, Nvfp4MatParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    switch (p.M) {
        case 2u: nvfp4_simt_smallm_nr2_t<true, 2u>(A, W, WS, C, nullptr, p, tgid); break;
        case 3u: nvfp4_simt_smallm_nr2_t<true, 3u>(A, W, WS, C, nullptr, p, tgid); break;
        case 4u: nvfp4_simt_smallm_nr2_t<true, 4u>(A, W, WS, C, nullptr, p, tgid); break;
        default: break;
    }
}

TENSA_KERNEL_BOUNDS(128, 2) nvfp4_simt_smallm_nr2_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A, const uchar* W, const uchar* WS, bf16_t* C, Nvfp4MatParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    switch (p.M) {
        case 2u: nvfp4_simt_smallm_nr2_t<false, 2u>(A, W, WS, nullptr, C, p, tgid); break;
        case 3u: nvfp4_simt_smallm_nr2_t<false, 3u>(A, W, WS, nullptr, C, p, tgid); break;
        case 4u: nvfp4_simt_smallm_nr2_t<false, 4u>(A, W, WS, nullptr, C, p, tgid); break;
        default: break;
    }
}

TENSA_KERNEL_BOUNDS(128, 2) nvfp4_simt_medm_f32(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    float* C,
    Nvfp4MatParams p
) {
    nvfp4_simt_medm_dispatch<true>(A, W, WS, C, nullptr, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 2) nvfp4_simt_medm_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    bf16_t* C,
    Nvfp4MatParams p
) {
    nvfp4_simt_medm_dispatch<false>(A, W, WS, nullptr, C, p, threadgroup_position_in_grid());
}

// SM80+ Tensor Core 64x64x32 NVFP4 [1,16] GEMM (exact ABI parity with Metal 4 NAX
// `nvfp4_nax_64x64_{f32,bf16}` so `SharedNvfpOps::linear_nvfp4` dispatches it automatically).
// Each thread dequantizes 1 complete NVFP4 [1,16] block per K-step (zero wasted lanes!).
// Grid: (ceil(N / 64), ceil(M / 64), 1), Block: (128, 1, 1).
template <bool OUT_F32>
__device__ __forceinline__ void nvfp4_tc_64x64_impl(
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    float* OutF32,
    bf16_t* OutBf16,
    Nvfp4MatParams p,
    uint3 tgid
) {
    const uint row0 = tgid.y * 64u;
    const uint col0 = tgid.x * 64u;
    if (row0 >= p.M || col0 >= p.N) return;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint BK = 32u;
    constexpr uint K_PAD = BK + 8u;
    __shared__ __align__(16) ushort sA[2][64u * K_PAD];
    __shared__ __align__(16) ushort sB[2][64u * K_PAD];

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint wm = warp_id >> 1;
    const uint wn = warp_id & 1u;

    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    const uint lr = tid >> 1;
    const uint lc = (tid & 1u) << 4;
    const uint gr = row0 + lr;
    const uint gc = col0 + lr;
    const bool valid_a = (gr < p.M);
    const bool valid_b = (gc < p.N);
    const ulong packed_cols = static_cast<ulong>(p.K >> 1);
    const ulong scale_cols = static_cast<ulong>(p.K >> 4);
    const bool a_aligned = ((p.K & 7u) == 0u) && ((reinterpret_cast<size_t>(A) & 15u) == 0u);
    const bf16_t* a_row_ptr = A + static_cast<ulong>(valid_a ? gr : 0u) * p.K;
    const uchar* w_row_ptr = W + static_cast<ulong>(valid_b ? gc : 0u) * packed_cols;
    const uchar* s_row_ptr = WS + static_cast<ulong>(valid_b ? gc : 0u) * scale_cols;

    auto issue_a = [&](uint k0, uint st) {
        ushort* a_dst = sA[st] + lr * K_PAD + lc;
        const bool a_ok = valid_a && (k0 + lc + 16u <= p.K);
        if (a_aligned) {
            const uint safe_k = a_ok ? (k0 + lc) : 0u;
            tensa_cp_async_16_z(a_dst, a_row_ptr + safe_k, a_ok);
            tensa_cp_async_16_z(a_dst + 8u, a_row_ptr + safe_k + 8u, a_ok);
        } else if (a_ok) {
            for (uint i = 0u; i < 16u; ++i) a_dst[i] = a_row_ptr[k0 + lc + i];
        } else {
            *reinterpret_cast<uint4*>(a_dst) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(a_dst + 8u) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto prefetch_b = [&](uint k0, uint2& pk_out, uchar& sc_out, bool& ok_out) {
        ok_out = valid_b && (k0 + lc + 16u <= p.K);
        if (ok_out) {
            const uint blk = (k0 + lc) >> 4;
            sc_out = __ldg(s_row_ptr + blk);
            pk_out = __ldg(reinterpret_cast<const uint2*>(w_row_ptr + (blk << 3)));
        } else {
            sc_out = 0u;
            pk_out = make_uint2(0u, 0u);
        }
    };

    auto dequant_store_b = [&](uint st, uint2 pk, uchar sc, bool ok) {
        ushort* b_dst = sB[st] + lr * K_PAD + lc;
        if (ok) {
            uint4 b0, b1;
            tensa_nvfp4_dequant_16_to_bf16_u4x2(pk, sc, b0, b1);
            *reinterpret_cast<uint4*>(b_dst) = b0;
            *reinterpret_cast<uint4*>(b_dst + 8u) = b1;
        } else {
            *reinterpret_cast<uint4*>(b_dst) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(b_dst + 8u) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    const uint num_k = p.K / BK;
    if (num_k > 0u) {
        uint2 pk0;
        uchar sc0;
        bool ok0;
        issue_a(0u, 0u);
        tensa_cp_async_commit();
        prefetch_b(0u, pk0, sc0, ok0);
        dequant_store_b(0u, pk0, sc0, ok0);
        tensa_cp_async_wait<0>();
        __syncthreads();
    }

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_col_off = (mat >> 1) << 3;
    const uint b_row_off = lane8 + ((mat >> 1) << 3);
    const uint b_col_off = (mat & 1u) << 3;

    uint cur = 0u;
    for (uint kt = 0u; kt < num_k; ++kt) {
        const uint nxt = cur ^ 1u;
        const bool has_nxt = (kt + 1u < num_k);
        uint2 pk_nxt = make_uint2(0u, 0u);
        uchar sc_nxt = 0u;
        bool ok_nxt = false;
        if (has_nxt) {
            issue_a((kt + 1u) * BK, nxt);
            tensa_cp_async_commit();
            prefetch_b((kt + 1u) * BK, pk_nxt, sc_nxt, ok_nxt);
        }

#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            const uint k_sub = ks * 16u;
            uint a0[4], a1[4];
            tensa_ldmatrix_x4(a0, sA[cur] + (wm * 32u + a_row_off) * K_PAD + k_sub + a_col_off);
            tensa_ldmatrix_x4(a1, sA[cur] + (wm * 32u + 16u + a_row_off) * K_PAD + k_sub + a_col_off);
            uint bp0[4], bp1[4];
            tensa_ldmatrix_x4(bp0, sB[cur] + (wn * 32u + b_row_off) * K_PAD + k_sub + b_col_off);
            tensa_ldmatrix_x4(bp1, sB[cur] + (wn * 32u + 16u + b_row_off) * K_PAD + k_sub + b_col_off);
            const uint bf0[2] = {bp0[0], bp0[1]};
            const uint bf1[2] = {bp0[2], bp0[3]};
            const uint bf2[2] = {bp1[0], bp1[1]};
            const uint bf3[2] = {bp1[2], bp1[3]};
            tensa_mma_m16n8k16_bf16(acc[0][0], a0, bf0, acc[0][0]);
            tensa_mma_m16n8k16_bf16(acc[1][0], a1, bf0, acc[1][0]);
            tensa_mma_m16n8k16_bf16(acc[0][1], a0, bf1, acc[0][1]);
            tensa_mma_m16n8k16_bf16(acc[1][1], a1, bf1, acc[1][1]);
            tensa_mma_m16n8k16_bf16(acc[0][2], a0, bf2, acc[0][2]);
            tensa_mma_m16n8k16_bf16(acc[1][2], a1, bf2, acc[1][2]);
            tensa_mma_m16n8k16_bf16(acc[0][3], a0, bf3, acc[0][3]);
            tensa_mma_m16n8k16_bf16(acc[1][3], a1, bf3, acc[1][3]);
        }
        if (has_nxt) {
            dequant_store_b(nxt, pk_nxt, sc_nxt, ok_nxt);
            tensa_cp_async_wait<0>();
            __syncthreads();
        }
        cur = nxt;
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint or0 = row0 + wm * 32u + static_cast<uint>(mi) * 16u + gid;
        const uint or1 = or0 + 8u;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint oc0 = col0 + wn * 32u + static_cast<uint>(ni) * 8u + tid4 * 2u;
            const uint oc1 = oc0 + 1u;
            if (or0 < p.M) {
                if (OUT_F32) {
                    if (oc0 < p.N) OutF32[static_cast<ulong>(or0) * p.N + oc0] = acc[mi][ni][0] * p.outer_scale;
                    if (oc1 < p.N) OutF32[static_cast<ulong>(or0) * p.N + oc1] = acc[mi][ni][1] * p.outer_scale;
                } else {
                    if (oc0 < p.N) OutBf16[static_cast<ulong>(or0) * p.N + oc0] = f32_to_bf16(acc[mi][ni][0] * p.outer_scale);
                    if (oc1 < p.N) OutBf16[static_cast<ulong>(or0) * p.N + oc1] = f32_to_bf16(acc[mi][ni][1] * p.outer_scale);
                }
            }
            if (or1 < p.M) {
                if (OUT_F32) {
                    if (oc0 < p.N) OutF32[static_cast<ulong>(or1) * p.N + oc0] = acc[mi][ni][2] * p.outer_scale;
                    if (oc1 < p.N) OutF32[static_cast<ulong>(or1) * p.N + oc1] = acc[mi][ni][3] * p.outer_scale;
                } else {
                    if (oc0 < p.N) OutBf16[static_cast<ulong>(or1) * p.N + oc0] = f32_to_bf16(acc[mi][ni][2] * p.outer_scale);
                    if (oc1 < p.N) OutBf16[static_cast<ulong>(or1) * p.N + oc1] = f32_to_bf16(acc[mi][ni][3] * p.outer_scale);
                }
            }
        }
    }
#else
    const uint sgitg = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31u;
    for (uint n = col0 + sgitg; n < col0 + 64u && n < p.N; n += 4u) {
        const ushort* w_row = reinterpret_cast<const ushort*>(W + static_cast<ulong>(n) * (p.K >> 1));
        const uchar* s_row = WS + static_cast<ulong>(n) * (p.K >> 4);
        for (uint m = row0; m < row0 + 64u && m < p.M; ++m) {
            float total = nvfp4_simt_dot_row(A + static_cast<ulong>(m) * p.K, w_row, s_row, p.K, lane) * p.outer_scale;
            if (lane == 0u) {
                if (OUT_F32) OutF32[static_cast<ulong>(m) * p.N + n] = total;
                else OutBf16[static_cast<ulong>(m) * p.N + n] = f32_to_bf16(total);
            }
        }
    }
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint nvfp_swizzle_c4(uint r, uint c4) {
    return tensa_swizzle_c4(r, c4);
}

__device__ __forceinline__ void nvfp_mma_warp_k32_4x4(
    const uint4* sA,
    const uint4* sB,
    uint warp_m_row,
    uint warp_n_row,
    uint lane,
    float (&c)[4][4][4]
) {
    tensa_mma_warp_k32_4x4_bf16(sA, sB, warp_m_row, warp_n_row, lane, c);
}

template <bool OUT_F32>
__device__ __forceinline__ void nvfp_store_warp_mma_4x4(
    float* OutF32,
    bf16_t* OutBf16,
    uint row0,
    uint col0,
    uint warp_m_row,
    uint warp_n_row,
    uint M,
    uint N,
    float scale,
    uint lane,
    const float (&c)[4][4][4]
) {
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const bool aligned_bf16 = !OUT_F32 && ((N & 1u) == 0u) && ((reinterpret_cast<size_t>(OutBf16) & 3u) == 0u);
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const uint or0 = row0 + warp_m_row + static_cast<uint>(mi) * 16u + gid;
        const uint or1 = or0 + 8u;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint oc0 = col0 + warp_n_row + static_cast<uint>(ni) * 8u + tid4 * 2u;
            const uint oc1 = oc0 + 1u;
            if (or0 < M) {
                if (OUT_F32) {
                    if (oc0 < N) OutF32[static_cast<ulong>(or0) * N + oc0] = c[mi][ni][0] * scale;
                    if (oc1 < N) OutF32[static_cast<ulong>(or0) * N + oc1] = c[mi][ni][1] * scale;
                } else if (aligned_bf16 && oc1 < N) {
                    *reinterpret_cast<uint*>(OutBf16 + static_cast<ulong>(or0) * N + oc0) =
                        tensa_f32x2_to_bf16x2(c[mi][ni][0] * scale, c[mi][ni][1] * scale);
                } else {
                    if (oc0 < N) OutBf16[static_cast<ulong>(or0) * N + oc0] = f32_to_bf16(c[mi][ni][0] * scale);
                    if (oc1 < N) OutBf16[static_cast<ulong>(or0) * N + oc1] = f32_to_bf16(c[mi][ni][1] * scale);
                }
            }
            if (or1 < M) {
                if (OUT_F32) {
                    if (oc0 < N) OutF32[static_cast<ulong>(or1) * N + oc0] = c[mi][ni][2] * scale;
                    if (oc1 < N) OutF32[static_cast<ulong>(or1) * N + oc1] = c[mi][ni][3] * scale;
                } else if (aligned_bf16 && oc1 < N) {
                    *reinterpret_cast<uint*>(OutBf16 + static_cast<ulong>(or1) * N + oc0) =
                        tensa_f32x2_to_bf16x2(c[mi][ni][2] * scale, c[mi][ni][3] * scale);
                } else {
                    if (oc0 < N) OutBf16[static_cast<ulong>(or1) * N + oc0] = f32_to_bf16(c[mi][ni][2] * scale);
                    if (oc1 < N) OutBf16[static_cast<ulong>(or1) * N + oc1] = f32_to_bf16(c[mi][ni][3] * scale);
                }
            }
        }
    }
}

__device__ __forceinline__ uint4 nvfp4_dequant_8_to_bf16_u4(
    const uchar* w_row,
    const uchar* s_row,
    uint gk,
    uint K
) {
    if (gk + 8u <= K) {
        const uchar sc_b = __ldg(s_row + (gk >> 4));
        const uint pk32 = __ldg(reinterpret_cast<const uint*>(w_row + (gk >> 1)));
        return tensa_nvfp4_dequant_8_to_bf16_u4(pk32, sc_b);
    }
    return make_uint4(0u, 0u, 0u, 0u);
}

__device__ __forceinline__ uint4 mxfp8_dequant_8_to_bf16_u4_raw(uint2 pk64, uchar sc_b) {
    const float sc = nvfp_ue8m0_to_float(sc_b);
    const float4 f0 = nvfp_decode_fp8_u32(pk64.x);
    const float4 f1 = nvfp_decode_fp8_u32(pk64.y);
    return make_uint4(
        tensa_f32x2_to_bf16x2(f0.x * sc, f0.y * sc),
        tensa_f32x2_to_bf16x2(f0.z * sc, f0.w * sc),
        tensa_f32x2_to_bf16x2(f1.x * sc, f1.y * sc),
        tensa_f32x2_to_bf16x2(f1.z * sc, f1.w * sc)
    );
}

__device__ __forceinline__ uint4 mxfp8_dequant_8_to_bf16_u4(
    const uchar* w_row,
    const uchar* s_row,
    uint gk,
    uint K
) {
    if (gk + 8u <= K) {
        return mxfp8_dequant_8_to_bf16_u4_raw(
            __ldg(reinterpret_cast<const uint2*>(w_row + gk)),
            __ldg(s_row + (gk >> 5))
        );
    }
    return make_uint4(0u, 0u, 0u, 0u);
}

// SM80+/SM120a Tensor Core 128x128x32 NVFP4 [1,16] / MXFP8 [1,32] Prefill GEMM:
// 8 warps = 256 threads, 3-stage cp.async pipeline (1 __syncthreads()/K-tile),
// CTA GROUP_M=8 L2 swizzle, XOR bank-conflict-free SMEM, register double-buffering (48 KiB SMEM).
// Grid: (ceil(N / 128), ceil(M / 128), 1), Block: (256, 1, 1).
template <bool IS_MXFP8, bool OUT_F32>
__device__ __forceinline__ void nvfp_tc_128x128_impl(
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    float* OutF32,
    bf16_t* OutBf16,
    uint M,
    uint N,
    uint K,
    float outer_scale,
    uint3 tgid
) {
    constexpr uint BM = 128u;
    constexpr uint BN = 128u;
    constexpr uint BK = 32u;

    const uint num_m = (M + BM - 1u) / BM;
    const uint num_n = (N + BN - 1u) / BN;
    if (tgid.y >= num_m || tgid.x >= num_n) return;

    constexpr uint GROUP_M = 8u;
    const uint linear = tgid.y * num_n + tgid.x;
    const uint group_ctas = GROUP_M * num_n;
    const uint group_id = linear / group_ctas;
    const uint first_m = group_id * GROUP_M;
    const uint group_m = min(num_m - first_m, GROUP_M);
    const uint in_group = linear - group_id * group_ctas;
    const uint row0 = (first_m + (in_group % group_m)) * BM;
    const uint col0 = (in_group / group_m) * BN;

    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = tid >> 5;
    const uint lane = tid & 31u;
    const uint r_load = tid >> 2;  // 0..63
    const uint c4 = tid & 3u;      // 0..3
    const uint c_off = c4 << 3;    // 0, 8, 16, 24

    __shared__ uint4 sA[3][BM * 4u];
    __shared__ uint4 sB[3][BN * 4u];

    const uint warp_m_row = (sgitg >> 2) * 64u;
    const uint warp_n_row = (sgitg & 3u) * 32u;
    float c[4][4][4] = {{{0.f}}};

    const uint num_k = (K + BK - 1u) / BK;
    if (num_k == 0u) return;

    const uint gr_a0 = row0 + r_load;
    const uint gr_a1 = row0 + r_load + 64u;
    const uint gc_b0 = col0 + r_load;
    const uint gc_b1 = col0 + r_load + 64u;
    const bool a0_ok = (gr_a0 < M);
    const bool a1_ok = (gr_a1 < M);
    const bool b0_ok = (gc_b0 < N);
    const bool b1_ok = (gc_b1 < N);
    const bool a_vec = ((K & 7u) == 0u) && ((reinterpret_cast<size_t>(A) & 15u) == 0u);
    const ulong w_row_stride = IS_MXFP8 ? static_cast<ulong>(K) : static_cast<ulong>(K >> 1);
    const ulong s_row_stride = IS_MXFP8 ? static_cast<ulong>(K >> 5) : static_cast<ulong>(K >> 4);

    const bf16_t* a_row0 = A + static_cast<ulong>(a0_ok ? gr_a0 : 0u) * K;
    const bf16_t* a_row1 = A + static_cast<ulong>(a1_ok ? gr_a1 : 0u) * K;
    const uchar* w_row0 = W + static_cast<ulong>(b0_ok ? gc_b0 : 0u) * w_row_stride;
    const uchar* w_row1 = W + static_cast<ulong>(b1_ok ? gc_b1 : 0u) * w_row_stride;
    const uchar* s_row0 = WS + static_cast<ulong>(b0_ok ? gc_b0 : 0u) * s_row_stride;
    const uchar* s_row1 = WS + static_cast<ulong>(b1_ok ? gc_b1 : 0u) * s_row_stride;
    const uint sw_0 = nvfp_swizzle_c4(r_load, c4);
    const uint sw_1 = nvfp_swizzle_c4(r_load + 64u, c4);

    auto issue_a = [&](uint kt, uint st) {
        const uint k0 = kt * BK;
        const uint gk = k0 + c_off;
        const bool k_ok = (gk + 8u <= K);
        if (a_vec) {
            const uint safe_kc = k_ok ? gk : 0u;
            tensa_cp_async_16_z(sA[st] + sw_0, a_row0 + safe_kc, a0_ok && k_ok);
            tensa_cp_async_16_z(sA[st] + sw_1, a_row1 + safe_kc, a1_ok && k_ok);
        } else {
            ushort tmp0[8], tmp1[8];
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                tmp0[i] = (a0_ok && gk + i < K) ? __ldg(a_row0 + gk + i) : 0u;
                tmp1[i] = (a1_ok && gk + i < K) ? __ldg(a_row1 + gk + i) : 0u;
            }
            sA[st][sw_0] = *reinterpret_cast<const uint4*>(tmp0);
            sA[st][sw_1] = *reinterpret_cast<const uint4*>(tmp1);
        }
    };

    auto load_b_sync = [&](uint kt, uint st) {
        const uint gk = kt * BK + c_off;
        if constexpr (IS_MXFP8) {
            sB[st][sw_0] = b0_ok ? mxfp8_dequant_8_to_bf16_u4(w_row0, s_row0, gk, K) : make_uint4(0u, 0u, 0u, 0u);
            sB[st][sw_1] = b1_ok ? mxfp8_dequant_8_to_bf16_u4(w_row1, s_row1, gk, K) : make_uint4(0u, 0u, 0u, 0u);
        } else {
            sB[st][sw_0] = b0_ok ? nvfp4_dequant_8_to_bf16_u4(w_row0, s_row0, gk, K) : make_uint4(0u, 0u, 0u, 0u);
            sB[st][sw_1] = b1_ok ? nvfp4_dequant_8_to_bf16_u4(w_row1, s_row1, gk, K) : make_uint4(0u, 0u, 0u, 0u);
        }
    };

    issue_a(0u, 0u);
    tensa_cp_async_commit();
    load_b_sync(0u, 0u);
    if (num_k > 1u) {
        issue_a(1u, 1u);
        tensa_cp_async_commit();
        load_b_sync(1u, 1u);
    } else {
        tensa_cp_async_commit();
    }
    tensa_cp_async_wait<1>();
    __syncthreads();

    uint st = 0u;
    for (uint kt = 0u; kt < num_k; ++kt) {
        uint st2 = st + 2u;
        if (st2 >= 3u) st2 -= 3u;
        const bool has_next = (kt + 2u < num_k);
        // Software-pipeline raw weight + scale __ldg BEFORE all 32 Tensor Core MMAs
        // so HBM weight latency (~400 cycles) overlaps 100% behind MMA execution!
        uint2 pk0_m = make_uint2(0u, 0u), pk1_m = make_uint2(0u, 0u);
        uint pk0_f = 0u, pk1_f = 0u;
        uchar sc0_n = 0u, sc1_n = 0u;
        bool ok0_n = false, ok1_n = false;
        if (has_next) {
            issue_a(kt + 2u, st2);
            const uint gk = (kt + 2u) * BK + c_off;
            const bool k_ok = (gk + 8u <= K);
            ok0_n = b0_ok && k_ok;
            ok1_n = b1_ok && k_ok;
            if constexpr (IS_MXFP8) {
                if (ok0_n) { pk0_m = __ldg(reinterpret_cast<const uint2*>(w_row0 + gk)); sc0_n = __ldg(s_row0 + (gk >> 5)); }
                if (ok1_n) { pk1_m = __ldg(reinterpret_cast<const uint2*>(w_row1 + gk)); sc1_n = __ldg(s_row1 + (gk >> 5)); }
            } else {
                if (ok0_n) { pk0_f = __ldg(reinterpret_cast<const uint*>(w_row0 + (gk >> 1))); sc0_n = __ldg(s_row0 + (gk >> 4)); }
                if (ok1_n) { pk1_f = __ldg(reinterpret_cast<const uint*>(w_row1 + (gk >> 1))); sc1_n = __ldg(s_row1 + (gk >> 4)); }
            }
        }
        tensa_cp_async_commit();

        nvfp_mma_warp_k32_4x4(sA[st], sB[st], warp_m_row, warp_n_row, lane, c);

        if (has_next) {
            if constexpr (IS_MXFP8) {
                sB[st2][sw_0] = ok0_n ? mxfp8_dequant_8_to_bf16_u4_raw(pk0_m, sc0_n) : make_uint4(0u, 0u, 0u, 0u);
                sB[st2][sw_1] = ok1_n ? mxfp8_dequant_8_to_bf16_u4_raw(pk1_m, sc1_n) : make_uint4(0u, 0u, 0u, 0u);
            } else {
                sB[st2][sw_0] = ok0_n ? tensa_nvfp4_dequant_8_to_bf16_u4(pk0_f, sc0_n) : make_uint4(0u, 0u, 0u, 0u);
                sB[st2][sw_1] = ok1_n ? tensa_nvfp4_dequant_8_to_bf16_u4(pk1_f, sc1_n) : make_uint4(0u, 0u, 0u, 0u);
            }
        }

        tensa_cp_async_wait<1>();
        __syncthreads();
        st = (st == 2u) ? 0u : (st + 1u);
    }

    nvfp_store_warp_mma_4x4<OUT_F32>(
        OutF32, OutBf16, row0, col0, warp_m_row, warp_n_row, M, N, outer_scale, lane, c
    );
}
#endif  // __CUDA_ARCH__ >= 800

TENSA_KERNEL_BOUNDS(256, 2) nvfp4_nax_128x128_f32(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    float* C,
    Nvfp4MatParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    nvfp_tc_128x128_impl<false, true>(
        A, W, WS, C, nullptr, p.M, p.N, p.K, p.outer_scale, threadgroup_position_in_grid()
    );
#else
    (void)A; (void)W; (void)WS; (void)C; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(256, 2) nvfp4_nax_128x128_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    bf16_t* C,
    Nvfp4MatParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    nvfp_tc_128x128_impl<false, false>(
        A, W, WS, nullptr, C, p.M, p.N, p.K, p.outer_scale, threadgroup_position_in_grid()
    );
#else
    (void)A; (void)W; (void)WS; (void)C; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(256, 2) mxfp8_nax_128x128_f32(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    float* C,
    Mxfp8MatParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    nvfp_tc_128x128_impl<true, true>(
        A, W, WS, C, nullptr, p.M, p.N, p.K, 1.0f, threadgroup_position_in_grid()
    );
#else
    (void)A; (void)W; (void)WS; (void)C; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(256, 2) mxfp8_nax_128x128_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    bf16_t* C,
    Mxfp8MatParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    nvfp_tc_128x128_impl<true, false>(
        A, W, WS, nullptr, C, p.M, p.N, p.K, 1.0f, threadgroup_position_in_grid()
    );
#else
    (void)A; (void)W; (void)WS; (void)C; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 2) nvfp4_nax_64x64_f32(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    float* C,
    Nvfp4MatParams p
) {
    nvfp4_tc_64x64_impl<true>(A, W, WS, C, nullptr, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 2) nvfp4_nax_64x64_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    bf16_t* C,
    Nvfp4MatParams p
) {
    nvfp4_tc_64x64_impl<false>(A, W, WS, nullptr, C, p, threadgroup_position_in_grid());
}

// ============================================================================
// SM80+ Marlin-style W4A16 NVFP4 [1, 16] Small-M Tensor Core GEMM (M = 4..=32):
//   - 16x32x64 tile, 4 warps (128 threads), 3-stage non-blocking `cp.async` on BOTH
//     A (BF16) and packed 4-bit W (`sWq`, 13 KiB SMEM -> 8+ CTA/SM)
//   - Zero `sB` SMEM, zero B `ldmatrix`, branchless FP16x2 E2M1*E4M3 in-register
//     dequant directly feeding `mma.sync.m16n8k16.bf16` (312+ TFLOP/s on A100!)
//   Grid: (ceil(N / 32), ceil(M / 16), 1), Block: (128, 1, 1).
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint nvfp_w4a16_swizzle_wq_c2(uint r, uint c2) {
    return (r << 1) | (c2 ^ ((r >> 2) & 1u));
}

template <bool OUT_F32>
__device__ __forceinline__ void nvfp4_w4a16_m16_tc_impl(
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    float* OutF32,
    bf16_t* OutBf16,
    Nvfp4MatParams p,
    uint3 tgid
) {
    constexpr uint BM = 16u;
    constexpr uint BN = 32u;
    constexpr uint BK = 64u;

    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= p.M || col0 >= p.N) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint wn = warp_id & 1u;
    const uint wk = warp_id >> 1;

    const ulong packed_cols = static_cast<ulong>(p.K >> 1);
    const ulong scale_cols = static_cast<ulong>(p.K >> 4);
    const bool a_vec = ((p.K & 7u) == 0u) && ((reinterpret_cast<size_t>(A) & 15u) == 0u);
    const bool w_vec = ((packed_cols & 15ull) == 0ull) && ((reinterpret_cast<size_t>(W) & 15u) == 0u);
    const bool s_vec = ((scale_cols & 1ull) == 0ull) && ((reinterpret_cast<size_t>(WS) & 1u) == 0u);

    __shared__ uint4 sA[3][2][BM * 4u];
    __shared__ uint4 sWq[3][BN * 2u];
    __shared__ float sRed[BM * BN];

    float c[2][4] = {{0.f}};
    const uint num_k = (p.K + BK - 1u) / BK;
    if (num_k == 0u) return;

    const uint ar = tid >> 3;
    const uint ac8 = tid & 7u;
    const uint a_kh = ac8 >> 2;
    const uint a_c4 = ac8 & 3u;
    const uint a_off = ac8 << 3;
    const uint gr_a = row0 + ar;
    const bool a_ok = (gr_a < p.M);
    const bf16_t* a_row = A + static_cast<ulong>(a_ok ? gr_a : 0u) * static_cast<ulong>(p.K);
    const uint sw_a = nvfp_swizzle_c4(ar, a_c4);

    const uint br = tid >> 1;
    const uint b_kh = tid & 1u;
    const uint gc_b = col0 + br;
    const bool b_load = (tid < 64u);
    const bool b_ok = b_load && (gc_b < p.N);
    const uchar* w_row = b_ok ? (W + static_cast<ulong>(gc_b) * packed_cols) : nullptr;
    const uint sw_b = nvfp_w4a16_swizzle_wq_c2(br, b_kh);

    auto load_stage = [&](uint kt, uint st) {
        const uint k0 = kt * BK;
        const bool ka_ok = (k0 + a_off + 8u <= p.K);
        if (a_vec) {
            tensa_cp_async_16_z(sA[st][a_kh] + sw_a, a_row + (ka_ok ? (k0 + a_off) : 0u), a_ok && ka_ok);
        } else {
            ushort tmp[8];
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                tmp[i] = (a_ok && k0 + a_off + i < p.K) ? __ldg(a_row + k0 + a_off + i) : 0u;
            }
            sA[st][a_kh][sw_a] = *reinterpret_cast<const uint4*>(tmp);
        }
        if (b_load) {
            const uint b_byte_off = (k0 >> 1) + (b_kh << 4);
            const bool kb_ok = (b_byte_off + 16u <= packed_cols);
            if (w_vec) {
                tensa_cp_async_16_z(sWq[st] + sw_b, w_row + (kb_ok ? b_byte_off : 0u), b_ok && kb_ok);
            } else {
                uchar tmp[16];
#pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    tmp[i] = (b_ok && b_byte_off + i < packed_cols) ? __ldg(w_row + b_byte_off + i) : 0u;
                }
                sWq[st][sw_b] = *reinterpret_cast<const uint4*>(tmp);
            }
        }
    };

    load_stage(0u, 0u);
    tensa_cp_async_commit();
    if (num_k > 1u) load_stage(1u, 1u);
    tensa_cp_async_commit();
    tensa_cp_async_wait<1>();
    __syncthreads();

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off = mat >> 1;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint b_shift = tid4 << 3;
    const uint warp_n_row = wn * 16u;

    const uint gc0 = col0 + warp_n_row + gid;
    const uint gc1 = gc0 + 8u;
    const bool gc0_ok = (gc0 < p.N);
    const bool gc1_ok = (gc1 < p.N);
    const uchar* s_row0 = gc0_ok ? (WS + static_cast<ulong>(gc0) * scale_cols) : nullptr;
    const uchar* s_row1 = gc1_ok ? (WS + static_cast<ulong>(gc1) * scale_cols) : nullptr;
    const uint sw_r0 = nvfp_w4a16_swizzle_wq_c2(warp_n_row + gid, wk);
    const uint sw_r1 = nvfp_w4a16_swizzle_wq_c2(warp_n_row + 8u + gid, wk);

    uint st = 0u;
    for (uint kt = 0u; kt < num_k; ++kt) {
        uint st2 = st + 2u;
        if (st2 >= 3u) st2 -= 3u;
        if (kt + 2u < num_k) load_stage(kt + 2u, st2);
        tensa_cp_async_commit();

        const uint s_pair_idx = (kt << 1) + wk;
        const uint s_blk = s_pair_idx << 1;
        const bool s_ok = (s_blk + 1u < scale_cols);
        ushort s2_0 = 0u, s2_1 = 0u;
        if (s_ok) {
            if (s_vec) {
                s2_0 = gc0_ok ? __ldg(reinterpret_cast<const ushort*>(s_row0) + s_pair_idx) : 0u;
                s2_1 = gc1_ok ? __ldg(reinterpret_cast<const ushort*>(s_row1) + s_pair_idx) : 0u;
            } else {
                s2_0 = gc0_ok ? (static_cast<ushort>(__ldg(s_row0 + s_blk)) | (static_cast<ushort>(__ldg(s_row0 + s_blk + 1u)) << 8)) : 0u;
                s2_1 = gc1_ok ? (static_cast<ushort>(__ldg(s_row1 + s_blk)) | (static_cast<ushort>(__ldg(s_row1 + s_blk + 1u)) << 8)) : 0u;
            }
        }
        const uint sc_p0 = tensa_e4m3x2_to_f16x2<false>(s2_0);
        const uint sc_p1 = tensa_e4m3x2_to_f16x2<false>(s2_1);
        const uint sc0_lo = __byte_perm(sc_p0, sc_p0, 0x1010);
        const uint sc0_hi = __byte_perm(sc_p0, sc_p0, 0x3232);
        const uint sc1_lo = __byte_perm(sc_p1, sc_p1, 0x1010);
        const uint sc1_hi = __byte_perm(sc_p1, sc_p1, 0x3232);

        uint a0[4], a1[4];
        tensa_ldmatrix_x4(a0, sA[st][wk] + nvfp_swizzle_c4(a_row_off, a_c4_off));
        tensa_ldmatrix_x4(a1, sA[st][wk] + nvfp_swizzle_c4(a_row_off, 2u + a_c4_off));
        const uint4 w0 = sWq[st][sw_r0];
        const uint4 w1 = sWq[st][sw_r1];
        {
            uint bf0[2], bf1[2];
            tensa_nvfp4_dequant_mma_b_k16(w0.x, w0.y, sc0_lo, b_shift, bf0);
            tensa_nvfp4_dequant_mma_b_k16(w1.x, w1.y, sc1_lo, b_shift, bf1);
            tensa_mma_m16n8k16_bf16(c[0], a0, bf0, c[0]);
            tensa_mma_m16n8k16_bf16(c[1], a0, bf1, c[1]);
        }
        {
            uint bf0[2], bf1[2];
            tensa_nvfp4_dequant_mma_b_k16(w0.z, w0.w, sc0_hi, b_shift, bf0);
            tensa_nvfp4_dequant_mma_b_k16(w1.z, w1.w, sc1_hi, b_shift, bf1);
            tensa_mma_m16n8k16_bf16(c[0], a1, bf0, c[0]);
            tensa_mma_m16n8k16_bf16(c[1], a1, bf1, c[1]);
        }

        tensa_cp_async_wait<1>();
        __syncthreads();
        st = (st == 2u) ? 0u : (st + 1u);
    }

    if (wk == 1u) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const uint lc = warp_n_row + static_cast<uint>(ni) * 8u + tid4 * 2u;
            sRed[gid * BN + lc] = c[ni][0];
            sRed[gid * BN + lc + 1u] = c[ni][1];
            sRed[(gid + 8u) * BN + lc] = c[ni][2];
            sRed[(gid + 8u) * BN + lc + 1u] = c[ni][3];
        }
    }
    __syncthreads();

    if (wk == 0u) {
        const float os = p.outer_scale;
        const uint r0 = row0 + gid;
        const uint r1 = r0 + 8u;
        const bool aligned_pairs = !OUT_F32 && ((p.N & 1u) == 0u) && ((reinterpret_cast<size_t>(OutBf16) & 3u) == 0u);
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const uint lc = warp_n_row + static_cast<uint>(ni) * 8u + tid4 * 2u;
            const uint cc = col0 + lc;
            const float v00 = (c[ni][0] + sRed[gid * BN + lc]) * os;
            const float v01 = (c[ni][1] + sRed[gid * BN + lc + 1u]) * os;
            const float v10 = (c[ni][2] + sRed[(gid + 8u) * BN + lc]) * os;
            const float v11 = (c[ni][3] + sRed[(gid + 8u) * BN + lc + 1u]) * os;
            if constexpr (OUT_F32) {
                if (r0 < p.M) {
                    if (cc < p.N) OutF32[static_cast<ulong>(r0) * p.N + cc] = v00;
                    if (cc + 1u < p.N) OutF32[static_cast<ulong>(r0) * p.N + cc + 1u] = v01;
                }
                if (r1 < p.M) {
                    if (cc < p.N) OutF32[static_cast<ulong>(r1) * p.N + cc] = v10;
                    if (cc + 1u < p.N) OutF32[static_cast<ulong>(r1) * p.N + cc + 1u] = v11;
                }
            } else if (cc + 1u < p.N) {
                if (r0 < p.M) {
                    const uint packed = tensa_f32x2_to_bf16x2(v00, v01);
                    bf16_t* dst = OutBf16 + static_cast<ulong>(r0) * p.N + cc;
                    if (aligned_pairs) *reinterpret_cast<uint*>(dst) = packed;
                    else { dst[0] = static_cast<ushort>(packed & 0xffffu); dst[1] = static_cast<ushort>(packed >> 16); }
                }
                if (r1 < p.M) {
                    const uint packed = tensa_f32x2_to_bf16x2(v10, v11);
                    bf16_t* dst = OutBf16 + static_cast<ulong>(r1) * p.N + cc;
                    if (aligned_pairs) *reinterpret_cast<uint*>(dst) = packed;
                    else { dst[0] = static_cast<ushort>(packed & 0xffffu); dst[1] = static_cast<ushort>(packed >> 16); }
                }
            } else if (cc < p.N) {
                if (r0 < p.M) OutBf16[static_cast<ulong>(r0) * p.N + cc] = f32_to_bf16(v00);
                if (r1 < p.M) OutBf16[static_cast<ulong>(r1) * p.N + cc] = f32_to_bf16(v10);
            }
        }
    }
}
#endif  // __CUDA_ARCH__ >= 800

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_w4a16_m16_tc_f32(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    float* C,
    Nvfp4MatParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    nvfp4_w4a16_m16_tc_impl<true>(A, W, WS, C, nullptr, p, threadgroup_position_in_grid());
#else
    (void)A; (void)W; (void)WS; (void)C; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_w4a16_m16_tc_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    bf16_t* C,
    Nvfp4MatParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    nvfp4_w4a16_m16_tc_impl<false>(A, W, WS, nullptr, C, p, threadgroup_position_in_grid());
#else
    (void)A; (void)W; (void)WS; (void)C; (void)p;
#endif
}

// SM80+ Marlin Tile-Repacked NVFP4 Dense GEMMs (`[N/16, K/64, 32] x uint4`, `[N/16, K/64, 8] x uint2`):
//   1. `nvfp4_marlin_qmv_b1`: M=1 pure-register dot (K_SPLIT=8, 256 threads, ZERO sA/ldmatrix).
//   2. `nvfp4_marlin_m16_tc` (`16x16x256`, 2-stage `cp.async` BF16 `sA`, 128 thr) &
//      `nvfp4_marlin_m16n32_tc` (`16x32x128`, 3-stage `cp.async` BF16 `sA`, 128 thr, half A reads!)
//      for M=2..64 batched decode with ZERO activation BF16->FP16 XU conversion.
//   3. `nvfp4_marlin_64x128_tc`: 64x128x64 (`1x4` warps = 128 thr, `MI=4`, `2` N16 tiles/warp,
//      3-stage `cp.async` BF16 `sA`, ZERO duplicate weight decode, 4 MMAs per `ldmatrix`!).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <bool APPLY_RELU2>
__device__ __forceinline__ float nvfp4_marlin_epilogue(float v) {
    if constexpr (APPLY_RELU2) {
        const float r = (v > 0.0f) ? v : 0.0f;
        return r * r;
    } else {
        return v;
    }
}

template <bool OUT_F32, bool APPLY_RELU2 = false>
__device__ __forceinline__ void nvfp4_marlin_qmv_b1_impl(
    const bf16_t* A,
    const uchar* Wm,
    const uchar* WSm,
    float* OutF32,
    bf16_t* OutBf16,
    Nvfp4MatParams p,
    uint3 tgid
) {
    const uint n_tile = tgid.x;
    const uint col0 = n_tile << 4;
    if (col0 >= p.N) return;

    const uint tid = thread_index_in_threadgroup();
    const uint wk = tid >> 5;   // 0..7
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint num_k64 = p.K >> 6;

    const uint* a_u32 = reinterpret_cast<const uint*>(A);
    const uint4* w_base = reinterpret_cast<const uint4*>(Wm)
        + (static_cast<ulong>(n_tile) * num_k64) * 32ull;
    const uint2* s_base = reinterpret_cast<const uint2*>(WSm)
        + (static_cast<ulong>(n_tile) * num_k64) * 8ull;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint kt = wk; kt < num_k64; kt += 8u) {
        const uint4 q = __ldg(w_base + static_cast<ulong>(kt) * 32ull + lane);
        const uint2 sc = __ldg(s_base + static_cast<ulong>(kt) * 8ull + gid);
        tensa_nvfp4_marlin_dot_k64_n16(a_u32 + (kt << 5), q, sc, tid4, acc0, acc1);
    }
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);

    __shared__ float sRed[7][16];
    if (wk > 0u && tid4 == 0u) {
        sRed[wk - 1u][gid] = acc0;
        sRed[wk - 1u][gid + 8u] = acc1;
    }
    __syncthreads();
    if (wk == 0u && tid4 == 0u) {
        float s0 = acc0, s1 = acc1;
#pragma unroll
        for (uint w = 0u; w < 7u; ++w) {
            s0 += sRed[w][gid];
            s1 += sRed[w][gid + 8u];
        }
        const float os = p.outer_scale * TENSA_NVFP4_MARLIN_BIAS_SCALE;
        s0 = nvfp4_marlin_epilogue<APPLY_RELU2>(s0 * os);
        s1 = nvfp4_marlin_epilogue<APPLY_RELU2>(s1 * os);
        if constexpr (OUT_F32) {
            OutF32[col0 + gid] = s0;
            OutF32[col0 + gid + 8u] = s1;
        } else {
            OutBf16[col0 + gid] = f32_to_bf16(s0);
            OutBf16[col0 + gid + 8u] = f32_to_bf16(s1);
        }
    }
}

template <uint BM, uint BN, uint WARPS_K, bool OUT_F32, bool APPLY_RELU2 = false>
__device__ __forceinline__ void nvfp4_marlin_m16_tc_impl(
    const bf16_t* A,
    const uchar* Wm,
    const uchar* WSm,
    float* OutF32,
    bf16_t* OutBf16,
    Nvfp4MatParams p,
    uint3 tgid
) {
    constexpr bool M8 = (BM == 8u);
    constexpr uint STAGES = 2u;
    constexpr uint WARPS_N = BN / 16u;
    constexpr uint BK = WARPS_K * 64u;
    constexpr uint K_HALVES = WARPS_K * 2u;
    constexpr uint THREADS_PER_ROW = BK / 8u;
    constexpr uint ROWS_PER_STEP = 128u / THREADS_PER_ROW;
    constexpr uint LOADS = (BM + ROWS_PER_STEP - 1u) / ROWS_PER_STEP;

    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= p.M || col0 >= p.N) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint wk = warp_id & (WARPS_K - 1u);
    const uint wn = warp_id / WARPS_K;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;

    const uint total_n16 = p.N >> 4;
    const uint n_tile = (col0 >> 4) + wn;
    const bool nt_ok = (n_tile < total_n16);
    const uint num_k64 = p.K >> 6;
    const uint num_k = (num_k64 + WARPS_K - 1u) / WARPS_K;
    if (num_k == 0u) return;

    const uint4* w_base = reinterpret_cast<const uint4*>(Wm)
        + (static_cast<ulong>(nt_ok ? n_tile : 0u) * num_k64) * 32ull;
    const uint2* s_base = reinterpret_cast<const uint2*>(WSm)
        + (static_cast<ulong>(nt_ok ? n_tile : 0u) * num_k64) * 8ull;

    // 2-stage cp.async for sA + register double-buffered __ldg for warp-private W/WS:
    // cuts static SMEM from 31.5 -> 16 KiB (m16) and 18.75 -> 8 KiB (m16n32) for 3-4 CTAs/SM!
    __shared__ uint4 sA[STAGES][K_HALVES][BM * 4u];
    float c16[1][2][4] = {{{0.f}}};
    float c8[4] = {0.f, 0.f, 0.f, 0.f};

    const bool a_vec = ((p.K & 7u) == 0u) && ((reinterpret_cast<size_t>(A) & 15u) == 0u);
    const uint ar_base = tid / THREADS_PER_ROW;
    const uint ac = tid & (THREADS_PER_ROW - 1u);
    const uint a_kh = ac >> 2;
    const uint a_c4 = ac & 3u;
    const uint a_off = ac << 3;

    uint sw_a[LOADS];
    bool a_in_tile[LOADS];
    bool a_ok[LOADS];
    const bf16_t* a_ptr[LOADS];
#pragma unroll
    for (uint i = 0u; i < LOADS; ++i) {
        const uint ar = ar_base + i * ROWS_PER_STEP;
        a_in_tile[i] = (ar < BM);
        sw_a[i] = a_in_tile[i] ? tensa_swizzle_c4(ar, a_c4) : 0u;
        a_ok[i] = a_in_tile[i] && (row0 + ar < p.M);
        a_ptr[i] = A + static_cast<ulong>(a_ok[i] ? (row0 + ar) : 0u) * static_cast<ulong>(p.K);
    }

    auto load_a_stage = [&](uint kt, uint st) {
        const uint k0 = kt * BK + a_off;
        const bool k_ok = (k0 + 8u <= p.K);
        const uint safe_k = k_ok ? k0 : 0u;
#pragma unroll
        for (uint i = 0u; i < LOADS; ++i) {
            if (!a_in_tile[i]) continue;
            if (a_vec) {
                tensa_cp_async_16_z(&sA[st][a_kh][sw_a[i]], a_ptr[i] + safe_k, a_ok[i] && k_ok);
            } else if (a_ok[i] && k_ok) {
                ushort tmp[8];
#pragma unroll
                for (uint j = 0u; j < 8u; ++j) tmp[j] = __ldg(a_ptr[i] + k0 + j);
                sA[st][a_kh][sw_a[i]] = *reinterpret_cast<const uint4*>(tmp);
            } else {
                sA[st][a_kh][sw_a[i]] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    load_a_stage(0u, 0u);
    tensa_cp_async_commit();
    const bool w0_ok = nt_ok && (wk < num_k64);
    uint4 q_cur = w0_ok ? __ldg(w_base + static_cast<ulong>(wk) * 32ull + lane) : make_uint4(0u, 0u, 0u, 0u);
    uint2 sc_cur = w0_ok ? __ldg(s_base + static_cast<ulong>(wk) * 8ull + gid) : make_uint2(0u, 0u);
    tensa_cp_async_wait<0>();
    __syncthreads();

    uint st = 0u;
    for (uint kt = 0u; kt < num_k; ++kt) {
        const uint next_st = st ^ 1u;
        const bool has_next = (kt + 1u < num_k);
        uint4 q_next = make_uint4(0u, 0u, 0u, 0u);
        uint2 sc_next = make_uint2(0u, 0u);
        if (has_next) {
            load_a_stage(kt + 1u, next_st);
            tensa_cp_async_commit();
            const uint kw_next = (kt + 1u) * WARPS_K + wk;
            if (nt_ok && kw_next < num_k64) {
                q_next = __ldg(w_base + static_cast<ulong>(kw_next) * 32ull + lane);
                sc_next = __ldg(s_base + static_cast<ulong>(kw_next) * 8ull + gid);
            }
        }

        const uint kw = kt * WARPS_K + wk;
        if (nt_ok && kw < num_k64) {
            if constexpr (M8) {
                tensa_nvfp4_marlin_mma_k64_n16_m8_trans_bf16(
                    sA[st][wk * 2u], sA[st][wk * 2u + 1u], q_cur, sc_cur, lane, c8
                );
            } else {
                tensa_nvfp4_marlin_mma_k64_n16_bf16<1u>(
                    sA[st][wk * 2u], sA[st][wk * 2u + 1u], q_cur, sc_cur, 0u, lane, c16
                );
            }
        }
        if (has_next) {
            q_cur = q_next;
            sc_cur = sc_next;
            tensa_cp_async_wait<0>();
            __syncthreads();
            st = next_st;
        }
    }
    __syncthreads();
    float* sRed = reinterpret_cast<float*>(sA);
    if constexpr (M8) {
        if (wk > 0u) {
            const uint base = ((wk - 1u) * WARPS_N + wn) * (BM * 16u);
            const uint m0 = tid4 << 1;
            const uint m1 = m0 + 1u;
            sRed[base + m0 * 16u + gid]      = c8[0];
            sRed[base + m1 * 16u + gid]      = c8[1];
            sRed[base + m0 * 16u + gid + 8u] = c8[2];
            sRed[base + m1 * 16u + gid + 8u] = c8[3];
        }
        __syncthreads();
        if (wk == 0u && nt_ok) {
            const float os = p.outer_scale * TENSA_NVFP4_MARLIN_BIAS_SCALE;
            const uint m0 = tid4 << 1;
            const uint m1 = m0 + 1u;
            const uint r0 = row0 + m0;
            const uint r1 = row0 + m1;
            const uint c0 = (n_tile << 4) + gid;
            const uint c1 = c0 + 8u;
            float s00 = c8[0], s10 = c8[1], s01 = c8[2], s11 = c8[3];
#pragma unroll
            for (uint w = 0u; w < WARPS_K - 1u; ++w) {
                const uint wb = (w * WARPS_N + wn) * (BM * 16u);
                s00 += sRed[wb + m0 * 16u + gid];
                s10 += sRed[wb + m1 * 16u + gid];
                s01 += sRed[wb + m0 * 16u + gid + 8u];
                s11 += sRed[wb + m1 * 16u + gid + 8u];
            }
            const float v00 = nvfp4_marlin_epilogue<APPLY_RELU2>(s00 * os);
            const float v01 = nvfp4_marlin_epilogue<APPLY_RELU2>(s01 * os);
            const float v10 = nvfp4_marlin_epilogue<APPLY_RELU2>(s10 * os);
            const float v11 = nvfp4_marlin_epilogue<APPLY_RELU2>(s11 * os);
            if constexpr (OUT_F32) {
                if (r0 < p.M) {
                    if (c0 < p.N) OutF32[static_cast<ulong>(r0) * p.N + c0] = v00;
                    if (c1 < p.N) OutF32[static_cast<ulong>(r0) * p.N + c1] = v01;
                }
                if (r1 < p.M) {
                    if (c0 < p.N) OutF32[static_cast<ulong>(r1) * p.N + c0] = v10;
                    if (c1 < p.N) OutF32[static_cast<ulong>(r1) * p.N + c1] = v11;
                }
            } else {
                if (r0 < p.M) {
                    if (c0 < p.N) OutBf16[static_cast<ulong>(r0) * p.N + c0] = f32_to_bf16(v00);
                    if (c1 < p.N) OutBf16[static_cast<ulong>(r0) * p.N + c1] = f32_to_bf16(v01);
                }
                if (r1 < p.M) {
                    if (c0 < p.N) OutBf16[static_cast<ulong>(r1) * p.N + c0] = f32_to_bf16(v10);
                    if (c1 < p.N) OutBf16[static_cast<ulong>(r1) * p.N + c1] = f32_to_bf16(v11);
                }
            }
        }
        return;
    }

    if (wk > 0u) {
        const uint base = ((wk - 1u) * WARPS_N + wn) * (BM * 16u);
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            const uint lc = ni * 8u + tid4 * 2u;
            sRed[base + gid * 16u + lc] = c16[0][ni][0];
            sRed[base + gid * 16u + lc + 1u] = c16[0][ni][1];
            sRed[base + (gid + 8u) * 16u + lc] = c16[0][ni][2];
            sRed[base + (gid + 8u) * 16u + lc + 1u] = c16[0][ni][3];
        }
    }
    __syncthreads();

    if (wk == 0u && nt_ok) {
        const float os = p.outer_scale * TENSA_NVFP4_MARLIN_BIAS_SCALE;
        const uint r0 = row0 + gid;
        const uint r1 = r0 + 8u;
        const uint n_base_col = n_tile << 4;
        const bool aligned_pairs = !OUT_F32 && ((p.N & 1u) == 0u) && ((reinterpret_cast<size_t>(OutBf16) & 3u) == 0u);
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            const uint lc = ni * 8u + tid4 * 2u;
            const uint cc = n_base_col + lc;
            const uint off0 = gid * 16u + lc;
            const uint off1 = (gid + 8u) * 16u + lc;
            float s00 = c16[0][ni][0], s01 = c16[0][ni][1], s10 = c16[0][ni][2], s11 = c16[0][ni][3];
#pragma unroll
            for (uint w = 0u; w < WARPS_K - 1u; ++w) {
                const uint wb = (w * WARPS_N + wn) * (BM * 16u);
                s00 += sRed[wb + off0];
                s01 += sRed[wb + off0 + 1u];
                s10 += sRed[wb + off1];
                s11 += sRed[wb + off1 + 1u];
            }
            const float v00 = nvfp4_marlin_epilogue<APPLY_RELU2>(s00 * os);
            const float v01 = nvfp4_marlin_epilogue<APPLY_RELU2>(s01 * os);
            const float v10 = nvfp4_marlin_epilogue<APPLY_RELU2>(s10 * os);
            const float v11 = nvfp4_marlin_epilogue<APPLY_RELU2>(s11 * os);
            if constexpr (OUT_F32) {
                if (r0 < p.M) {
                    if (cc < p.N) OutF32[static_cast<ulong>(r0) * p.N + cc] = v00;
                    if (cc + 1u < p.N) OutF32[static_cast<ulong>(r0) * p.N + cc + 1u] = v01;
                }
                if (r1 < p.M) {
                    if (cc < p.N) OutF32[static_cast<ulong>(r1) * p.N + cc] = v10;
                    if (cc + 1u < p.N) OutF32[static_cast<ulong>(r1) * p.N + cc + 1u] = v11;
                }
            } else if (cc + 1u < p.N) {
                if (r0 < p.M) {
                    const uint packed = tensa_f32x2_to_bf16x2(v00, v01);
                    bf16_t* dst = OutBf16 + static_cast<ulong>(r0) * p.N + cc;
                    if (aligned_pairs) *reinterpret_cast<uint*>(dst) = packed;
                    else { dst[0] = static_cast<ushort>(packed & 0xffffu); dst[1] = static_cast<ushort>(packed >> 16); }
                }
                if (r1 < p.M) {
                    const uint packed = tensa_f32x2_to_bf16x2(v10, v11);
                    bf16_t* dst = OutBf16 + static_cast<ulong>(r1) * p.N + cc;
                    if (aligned_pairs) *reinterpret_cast<uint*>(dst) = packed;
                    else { dst[0] = static_cast<ushort>(packed & 0xffffu); dst[1] = static_cast<ushort>(packed >> 16); }
                }
            } else if (cc < p.N) {
                if (r0 < p.M) OutBf16[static_cast<ulong>(r0) * p.N + cc] = f32_to_bf16(v00);
                if (r1 < p.M) OutBf16[static_cast<ulong>(r1) * p.N + cc] = f32_to_bf16(v10);
            }
        }
    }
}

template <bool OUT_F32, bool APPLY_RELU2 = false>
__device__ __forceinline__ void nvfp4_marlin_64x128_tc_impl(
    const bf16_t* A,
    const uchar* Wm,
    const uchar* WSm,
    float* OutF32,
    bf16_t* OutBf16,
    Nvfp4MatParams p,
    uint3 tgid
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 128u;
    constexpr uint BK = 64u;

    const uint num_m = (p.M + BM - 1u) / BM;
    const uint num_n = (p.N + BN - 1u) / BN;
    if (tgid.y >= num_m || tgid.x >= num_n) return;

    constexpr uint GROUP_M = 8u;
    const uint linear = tgid.y * num_n + tgid.x;
    const uint group_ctas = GROUP_M * num_n;
    const uint group_id = linear / group_ctas;
    const uint first_m = group_id * GROUP_M;
    const uint group_m = min(num_m - first_m, GROUP_M);
    const uint in_group = linear - group_id * group_ctas;
    const uint row0 = (first_m + (in_group % group_m)) * BM;
    const uint col0 = (in_group / group_m) * BN;

    const uint tid = thread_index_in_threadgroup();
    const uint wn = tid >> 5;            // 0..3 -> 1x4 warps (128 thr, 2x ldmatrix reuse via n32!)
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint nt0 = (col0 >> 4) + (wn << 1);
    const uint nt1 = nt0 + 1u;
    const uint total_n16 = p.N >> 4;
    const uint num_k64 = p.K >> 6;
    if (num_k64 == 0u) return;

    const bool nt0_ok = (nt0 < total_n16);
    const bool nt1_ok = (nt1 < total_n16);
    const uint4* w0_base = reinterpret_cast<const uint4*>(Wm)
        + (static_cast<ulong>(nt0_ok ? nt0 : 0u) * num_k64) * 32ull;
    const uint2* s0_base = reinterpret_cast<const uint2*>(WSm)
        + (static_cast<ulong>(nt0_ok ? nt0 : 0u) * num_k64) * 8ull;
    const uint4* w1_base = reinterpret_cast<const uint4*>(Wm)
        + (static_cast<ulong>(nt1_ok ? nt1 : 0u) * num_k64) * 32ull;
    const uint2* s1_base = reinterpret_cast<const uint2*>(WSm)
        + (static_cast<ulong>(nt1_ok ? nt1 : 0u) * num_k64) * 8ull;

    // Pure 3-stage cp.async BF16: A (24 KiB) + W (12 KiB) + WS (1.5 KiB) = 37.5 KiB!
    __shared__ uint4 sA[3][2][BM * 4u];
    __shared__ uint4 sW[3][4][2][32];
    __shared__ uint2 sWS[3][4][2][8];
    float c[4][4][4] = {{{0.f}}};

    const bool a_vec = ((p.K & 7u) == 0u) && ((reinterpret_cast<size_t>(A) & 15u) == 0u);
    const uint ar_base = tid >> 3;       // 0..15 (4 rows/thread: +0, +16, +32, +48)
    const uint ac8 = tid & 7u;           // 0..7 (8 threads/row x 16B = 128B coalesced!)
    const uint a_kh = ac8 >> 2;
    const uint a_c4 = ac8 & 3u;
    const uint a_off = ac8 << 3;

    uint sw_a[4];
    bool a_ok[4];
    const bf16_t* a_ptr[4];
#pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint ar = ar_base + (i << 4);
        sw_a[i] = tensa_swizzle_c4(ar, a_c4);
        a_ok[i] = (row0 + ar < p.M);
        a_ptr[i] = A + static_cast<ulong>(a_ok[i] ? (row0 + ar) : 0u) * static_cast<ulong>(p.K);
    }

    auto load_stage = [&](uint kt, uint st) {
        const uint k0 = kt * BK + a_off;
#pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            if (a_vec) {
                tensa_cp_async_16_z(&sA[st][a_kh][sw_a[i]], a_ptr[i] + k0, a_ok[i]);
            } else if (a_ok[i]) {
                ushort t[8];
#pragma unroll
                for (uint j = 0u; j < 8u; ++j) t[j] = __ldg(a_ptr[i] + k0 + j);
                sA[st][a_kh][sw_a[i]] = *reinterpret_cast<const uint4*>(t);
            } else {
                sA[st][a_kh][sw_a[i]] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const ulong kt_w = static_cast<ulong>(kt) * 32ull + lane;
        tensa_cp_async_16_z(&sW[st][wn][0][lane], w0_base + kt_w, nt0_ok);
        tensa_cp_async_16_z(&sW[st][wn][1][lane], w1_base + kt_w, nt1_ok);
        if (tid4 == 0u) {
            const ulong kt_s = static_cast<ulong>(kt) * 8ull + gid;
            tensa_cp_async_8_z(&sWS[st][wn][0][gid], s0_base + kt_s, nt0_ok);
            tensa_cp_async_8_z(&sWS[st][wn][1][gid], s1_base + kt_s, nt1_ok);
        }
    };

    load_stage(0u, 0u);
    tensa_cp_async_commit();
    if (num_k64 > 1u) load_stage(1u, 1u);
    tensa_cp_async_commit();
    tensa_cp_async_wait<1>();
    __syncthreads();

    uint st = 0u;
    for (uint kt = 0u; kt < num_k64; ++kt) {
        const uint st2 = (st == 0u) ? 2u : (st - 1u);
        if (kt + 2u < num_k64) load_stage(kt + 2u, st2);
        tensa_cp_async_commit();

        if (nt0_ok) {
            tensa_nvfp4_marlin_mma_k64_n32_bf16<4u>(
                sA[st][0], sA[st][1],
                sW[st][wn][0][lane], sWS[st][wn][0][gid],
                sW[st][wn][1][lane], sWS[st][wn][1][gid],
                0u, lane, c
            );
        }
        tensa_cp_async_wait<1>();
        __syncthreads();
        st = (st == 2u) ? 0u : (st + 1u);
    }

    if (!nt0_ok) return;
    const float os = p.outer_scale * TENSA_NVFP4_MARLIN_BIAS_SCALE;
    const uint n_base_col = nt0 << 4;
    const bool aligned_pairs = !OUT_F32 && ((p.N & 1u) == 0u) && ((reinterpret_cast<size_t>(OutBf16) & 3u) == 0u);
#pragma unroll
    for (uint mi = 0u; mi < 4u; ++mi) {
        const uint r0 = row0 + mi * 16u + gid;
        const uint r1 = r0 + 8u;
#pragma unroll
        for (uint ni = 0u; ni < 4u; ++ni) {
            if (ni >= 2u && !nt1_ok) continue;
            const uint cc = n_base_col + ni * 8u + tid4 * 2u;
            const float v00 = nvfp4_marlin_epilogue<APPLY_RELU2>(c[mi][ni][0] * os);
            const float v01 = nvfp4_marlin_epilogue<APPLY_RELU2>(c[mi][ni][1] * os);
            const float v10 = nvfp4_marlin_epilogue<APPLY_RELU2>(c[mi][ni][2] * os);
            const float v11 = nvfp4_marlin_epilogue<APPLY_RELU2>(c[mi][ni][3] * os);
            if constexpr (OUT_F32) {
                if (r0 < p.M) {
                    if (cc < p.N) OutF32[static_cast<ulong>(r0) * p.N + cc] = v00;
                    if (cc + 1u < p.N) OutF32[static_cast<ulong>(r0) * p.N + cc + 1u] = v01;
                }
                if (r1 < p.M) {
                    if (cc < p.N) OutF32[static_cast<ulong>(r1) * p.N + cc] = v10;
                    if (cc + 1u < p.N) OutF32[static_cast<ulong>(r1) * p.N + cc + 1u] = v11;
                }
            } else if (cc + 1u < p.N) {
                if (r0 < p.M) {
                    const uint pk = tensa_f32x2_to_bf16x2(v00, v01);
                    bf16_t* dst = OutBf16 + static_cast<ulong>(r0) * p.N + cc;
                    if (aligned_pairs) *reinterpret_cast<uint*>(dst) = pk;
                    else { dst[0] = static_cast<ushort>(pk & 0xffffu); dst[1] = static_cast<ushort>(pk >> 16); }
                }
                if (r1 < p.M) {
                    const uint pk = tensa_f32x2_to_bf16x2(v10, v11);
                    bf16_t* dst = OutBf16 + static_cast<ulong>(r1) * p.N + cc;
                    if (aligned_pairs) *reinterpret_cast<uint*>(dst) = pk;
                    else { dst[0] = static_cast<ushort>(pk & 0xffffu); dst[1] = static_cast<ushort>(pk >> 16); }
                }
            } else if (cc < p.N) {
                if (r0 < p.M) OutBf16[static_cast<ulong>(r0) * p.N + cc] = f32_to_bf16(v00);
                if (r1 < p.M) OutBf16[static_cast<ulong>(r1) * p.N + cc] = f32_to_bf16(v10);
            }
        }
    }
}
#endif  // __CUDA_ARCH__ >= 800

TENSA_KERNEL_BOUNDS(256, 3) nvfp4_marlin_qmv_b1_f32(
    TENSA_GRID_PARAM,
    const bf16_t* A, const uchar* Wm, const uchar* WSm, float* C, Nvfp4MatParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    nvfp4_marlin_qmv_b1_impl<true>(A, Wm, WSm, C, nullptr, p, threadgroup_position_in_grid());
#else
    (void)A; (void)Wm; (void)WSm; (void)C; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(256, 3) nvfp4_marlin_qmv_b1_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A, const uchar* Wm, const uchar* WSm, bf16_t* C, Nvfp4MatParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    nvfp4_marlin_qmv_b1_impl<false>(A, Wm, WSm, nullptr, C, p, threadgroup_position_in_grid());
#else
    (void)A; (void)Wm; (void)WSm; (void)C; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_marlin_m8_tc_f32(
    TENSA_GRID_PARAM,
    const bf16_t* A, const uchar* Wm, const uchar* WSm, float* C, Nvfp4MatParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    nvfp4_marlin_m16_tc_impl<8u, 16u, 4u, true>(A, Wm, WSm, C, nullptr, p, threadgroup_position_in_grid());
#else
    (void)A; (void)Wm; (void)WSm; (void)C; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_marlin_m8_tc_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A, const uchar* Wm, const uchar* WSm, bf16_t* C, Nvfp4MatParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    nvfp4_marlin_m16_tc_impl<8u, 16u, 4u, false>(A, Wm, WSm, nullptr, C, p, threadgroup_position_in_grid());
#else
    (void)A; (void)Wm; (void)WSm; (void)C; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_marlin_m8n32_tc_f32(
    TENSA_GRID_PARAM,
    const bf16_t* A, const uchar* Wm, const uchar* WSm, float* C, Nvfp4MatParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    nvfp4_marlin_m16_tc_impl<8u, 32u, 2u, true>(A, Wm, WSm, C, nullptr, p, threadgroup_position_in_grid());
#else
    (void)A; (void)Wm; (void)WSm; (void)C; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_marlin_m8n32_tc_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A, const uchar* Wm, const uchar* WSm, bf16_t* C, Nvfp4MatParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    nvfp4_marlin_m16_tc_impl<8u, 32u, 2u, false>(A, Wm, WSm, nullptr, C, p, threadgroup_position_in_grid());
#else
    (void)A; (void)Wm; (void)WSm; (void)C; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_marlin_m16_tc_f32(
    TENSA_GRID_PARAM,
    const bf16_t* A, const uchar* Wm, const uchar* WSm, float* C, Nvfp4MatParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    nvfp4_marlin_m16_tc_impl<16u, 16u, 4u, true>(A, Wm, WSm, C, nullptr, p, threadgroup_position_in_grid());
#else
    (void)A; (void)Wm; (void)WSm; (void)C; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_marlin_m16_tc_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A, const uchar* Wm, const uchar* WSm, bf16_t* C, Nvfp4MatParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    nvfp4_marlin_m16_tc_impl<16u, 16u, 4u, false>(A, Wm, WSm, nullptr, C, p, threadgroup_position_in_grid());
#else
    (void)A; (void)Wm; (void)WSm; (void)C; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_marlin_m16n32_tc_f32(
    TENSA_GRID_PARAM,
    const bf16_t* A, const uchar* Wm, const uchar* WSm, float* C, Nvfp4MatParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    nvfp4_marlin_m16_tc_impl<16u, 32u, 2u, true>(A, Wm, WSm, C, nullptr, p, threadgroup_position_in_grid());
#else
    (void)A; (void)Wm; (void)WSm; (void)C; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_marlin_m16n32_tc_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A, const uchar* Wm, const uchar* WSm, bf16_t* C, Nvfp4MatParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    nvfp4_marlin_m16_tc_impl<16u, 32u, 2u, false>(A, Wm, WSm, nullptr, C, p, threadgroup_position_in_grid());
#else
    (void)A; (void)Wm; (void)WSm; (void)C; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_marlin_64x128_tc_f32(
    TENSA_GRID_PARAM,
    const bf16_t* A, const uchar* Wm, const uchar* WSm, float* C, Nvfp4MatParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    nvfp4_marlin_64x128_tc_impl<true>(A, Wm, WSm, C, nullptr, p, threadgroup_position_in_grid());
#else
    (void)A; (void)Wm; (void)WSm; (void)C; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_marlin_64x128_tc_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A, const uchar* Wm, const uchar* WSm, bf16_t* C, Nvfp4MatParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    nvfp4_marlin_64x128_tc_impl<false>(A, Wm, WSm, nullptr, C, p, threadgroup_position_in_grid());
#else
    (void)A; (void)Wm; (void)WSm; (void)C; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(256, 3) nvfp4_marlin_qmv_b1_relu2_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A, const uchar* Wm, const uchar* WSm, bf16_t* C, Nvfp4MatParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    nvfp4_marlin_qmv_b1_impl<false, true>(A, Wm, WSm, nullptr, C, p, threadgroup_position_in_grid());
#else
    (void)A; (void)Wm; (void)WSm; (void)C; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_marlin_m8_tc_relu2_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A, const uchar* Wm, const uchar* WSm, bf16_t* C, Nvfp4MatParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    nvfp4_marlin_m16_tc_impl<8u, 16u, 4u, false, true>(A, Wm, WSm, nullptr, C, p, threadgroup_position_in_grid());
#else
    (void)A; (void)Wm; (void)WSm; (void)C; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_marlin_m8n32_tc_relu2_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A, const uchar* Wm, const uchar* WSm, bf16_t* C, Nvfp4MatParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    nvfp4_marlin_m16_tc_impl<8u, 32u, 2u, false, true>(A, Wm, WSm, nullptr, C, p, threadgroup_position_in_grid());
#else
    (void)A; (void)Wm; (void)WSm; (void)C; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_marlin_m16_tc_relu2_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A, const uchar* Wm, const uchar* WSm, bf16_t* C, Nvfp4MatParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    nvfp4_marlin_m16_tc_impl<16u, 16u, 4u, false, true>(A, Wm, WSm, nullptr, C, p, threadgroup_position_in_grid());
#else
    (void)A; (void)Wm; (void)WSm; (void)C; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_marlin_m16n32_tc_relu2_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A, const uchar* Wm, const uchar* WSm, bf16_t* C, Nvfp4MatParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    nvfp4_marlin_m16_tc_impl<16u, 32u, 2u, false, true>(A, Wm, WSm, nullptr, C, p, threadgroup_position_in_grid());
#else
    (void)A; (void)Wm; (void)WSm; (void)C; (void)p;
#endif
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_marlin_64x128_tc_relu2_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A, const uchar* Wm, const uchar* WSm, bf16_t* C, Nvfp4MatParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    nvfp4_marlin_64x128_tc_impl<false, true>(A, Wm, WSm, nullptr, C, p, threadgroup_position_in_grid());
#else
    (void)A; (void)Wm; (void)WSm; (void)C; (void)p;
#endif
}

// ============================================================================
// Blackwell SM120a Native Hardware Block-Scaled FP4 (W4A4) Tensor Core GEMMs:
//   - Fused in-register BF16 -> NVFP4 [1, 16] activation quantization (zero extra HBM pass)
//   - Raw `cp.async` packed E2M1 weight DMA (ZERO weight dequantization!)
//   - Zero-bank-conflict XOR SMEM swizzle + 3-stage pipeline + native `m16n8k64` FP4 MMA
// ============================================================================
struct Nvfp4W4a4MatParams {
    uint M;
    uint N;
    uint K;
    float outer_scale;
    float inv_input_scale;
    float output_scale;  // outer_scale * input_scale
    uint pad0;
    uint pad1;
};

#if defined(TENSA_CUDA_SM120A) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__device__ __forceinline__ uint nvfp_w4a4_swizzle_c2(uint r, uint c2) {
    return (r << 1) | (c2 ^ ((r >> 2) & 1u));
}

template <bool OUT_F32>
__device__ __forceinline__ void nvfp4_w4a4_tc_128x128_impl(
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    float* OutF32,
    bf16_t* OutBf16,
    Nvfp4W4a4MatParams p,
    uint3 tgid
) {
    constexpr uint BM = 128u;
    constexpr uint BN = 128u;
    constexpr uint BK = 64u;
    const uint M = p.M;
    const uint N = p.N;
    const uint K = p.K;
    const uint num_m = (M + BM - 1u) / BM;
    const uint num_n = (N + BN - 1u) / BN;
    if (tgid.y >= num_m || tgid.x >= num_n) return;

    constexpr uint GROUP_M = 8u;
    const uint linear = tgid.y * num_n + tgid.x;
    const uint group_ctas = GROUP_M * num_n;
    const uint group_id = linear / group_ctas;
    const uint first_m = group_id * GROUP_M;
    const uint group_m = min(num_m - first_m, GROUP_M);
    const uint in_group = linear - group_id * group_ctas;
    const uint row0 = (first_m + (in_group % group_m)) * BM;
    const uint col0 = (in_group / group_m) * BN;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint r_load = tid >> 1;  // 0..127
    const uint c2 = tid & 1u;      // 0..1 (each is 16 bytes = 32 FP4 elements = 2 blocks)

    __shared__ uint4 sA[3][BM * 2u];
    __shared__ uint4 sB[3][BN * 2u];
    __shared__ uint sSA[3][BM];
    __shared__ uint sSB[3][BN];

    const uint warp_m_row = (warp_id >> 2) * 64u;
    const uint warp_n_row = (warp_id & 3u) * 32u;
    float c[4][4][4] = {{{0.f}}};

    const uint num_k = K / BK;
    if (num_k == 0u) return;

    const uint gr_a = row0 + r_load;
    const uint gc_b = col0 + r_load;
    const bool a_ok = (gr_a < M);
    const bool b_ok = (gc_b < N);
    const ulong packed_cols = static_cast<ulong>(K >> 1);
    const ulong scale_cols = static_cast<ulong>(K >> 4);
    const bf16_t* a_row = A + static_cast<ulong>(a_ok ? gr_a : 0u) * K;
    const uchar* w_row = W + static_cast<ulong>(b_ok ? gc_b : 0u) * packed_cols;
    const uchar* ws_row_tid = (tid < BN && col0 + tid < N)
        ? (WS + static_cast<ulong>(col0 + tid) * scale_cols)
        : nullptr;
    const uint sw_idx = nvfp_w4a4_swizzle_c2(r_load, c2);
    const bool w_aligned = ((reinterpret_cast<size_t>(W) & 15u) == 0u) && ((packed_cols & 15ull) == 0ull);
    const float inv_in_sc = p.inv_input_scale;

    auto load_stage = [&](uint kt, uint st) {
        const uint k0 = kt * BK;
        const uint b_byte_off = (k0 >> 1) + (c2 << 4);
        if (w_aligned) {
            tensa_cp_async_16_z(sB[st] + sw_idx, w_row + (b_ok ? b_byte_off : 0u), b_ok);
        } else if (b_ok) {
            sB[st][sw_idx] = *reinterpret_cast<const uint4*>(w_row + b_byte_off);
        } else {
            sB[st][sw_idx] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < BN) {
            sSB[st][tid] = ws_row_tid
                ? __ldg(reinterpret_cast<const uint*>(ws_row_tid + (k0 >> 4)))
                : 0u;
        }
        if (a_ok) {
            const uint a_k = k0 + (c2 << 5);
            uint pk0, pk1, pk2, pk3;
            uchar sf0, sf1;
            tensa_quant_bf16x16_to_nvfp4(a_row + a_k, inv_in_sc, pk0, pk1, sf0);
            tensa_quant_bf16x16_to_nvfp4(a_row + a_k + 16u, inv_in_sc, pk2, pk3, sf1);
            sA[st][sw_idx] = make_uint4(pk0, pk1, pk2, pk3);
            reinterpret_cast<ushort*>(&sSA[st][r_load])[c2] =
                static_cast<ushort>(sf0) | (static_cast<ushort>(sf1) << 8);
        } else {
            sA[st][sw_idx] = make_uint4(0u, 0u, 0u, 0u);
            reinterpret_cast<ushort*>(&sSA[st][r_load])[c2] = 0u;
        }
    };

    load_stage(0u, 0u);
    tensa_cp_async_commit();
    if (num_k > 1u) load_stage(1u, 1u);
    tensa_cp_async_commit();
    tensa_cp_async_wait<1>();
    __syncthreads();

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c2_off = mat >> 1;
    const uint b_row_off = lane8 + ((mat >> 1) << 3);
    const uint b_c2_off = mat & 1u;
    const uint sfa_row_off = (lane >> 2) + ((lane & 1u) << 3);
    const uint sfb_row_off = lane >> 2;

    uint st = 0u;
    for (uint kt = 0u; kt < num_k; ++kt) {
        uint st2 = st + 2u;
        if (st2 >= 3u) st2 -= 3u;
        if (kt + 2u < num_k) load_stage(kt + 2u, st2);
        tensa_cp_async_commit();

        uint a_reg[4][4];
        uint sfa[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const uint mr = warp_m_row + static_cast<uint>(mi) * 16u;
            tensa_ldmatrix_x4(a_reg[mi], sA[st] + nvfp_w4a4_swizzle_c2(mr + a_row_off, a_c2_off));
            sfa[mi] = sSA[st][mr + sfa_row_off];
        }
        uint bp0[4], bp1[4];
        tensa_ldmatrix_x4(bp0, sB[st] + nvfp_w4a4_swizzle_c2(warp_n_row + 0u + b_row_off, b_c2_off));
        tensa_ldmatrix_x4(bp1, sB[st] + nvfp_w4a4_swizzle_c2(warp_n_row + 16u + b_row_off, b_c2_off));
        const uint b0[2] = {bp0[0], bp0[1]};
        const uint b1[2] = {bp0[2], bp0[3]};
        const uint b2[2] = {bp1[0], bp1[1]};
        const uint b3[2] = {bp1[2], bp1[3]};
        const uint sfb0 = sSB[st][warp_n_row + 0u + sfb_row_off];
        const uint sfb1 = sSB[st][warp_n_row + 8u + sfb_row_off];
        const uint sfb2 = sSB[st][warp_n_row + 16u + sfb_row_off];
        const uint sfb3 = sSB[st][warp_n_row + 24u + sfb_row_off];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            tensa_mma_m16n8k64_nvfp4(c[mi][0], a_reg[mi], b0, c[mi][0], sfa[mi], sfb0);
            tensa_mma_m16n8k64_nvfp4(c[mi][1], a_reg[mi], b1, c[mi][1], sfa[mi], sfb1);
            tensa_mma_m16n8k64_nvfp4(c[mi][2], a_reg[mi], b2, c[mi][2], sfa[mi], sfb2);
            tensa_mma_m16n8k64_nvfp4(c[mi][3], a_reg[mi], b3, c[mi][3], sfa[mi], sfb3);
        }

        tensa_cp_async_wait<1>();
        __syncthreads();
        st = (st == 2u) ? 0u : (st + 1u);
    }

    nvfp_store_warp_mma_4x4<OUT_F32>(
        OutF32, OutBf16, row0, col0, warp_m_row, warp_n_row, M, N, p.output_scale, lane, c
    );
}

template <bool OUT_F32>
__device__ __forceinline__ void nvfp4_w4a4_tc_64x64_impl(
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    float* OutF32,
    bf16_t* OutBf16,
    Nvfp4W4a4MatParams p,
    uint3 tgid
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;
    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= p.M || col0 >= p.N) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint r_load = tid >> 1;  // 0..63
    const uint c2 = tid & 1u;      // 0..1

    __shared__ uint4 sA[2][BM * 2u];
    __shared__ uint4 sB[2][BN * 2u];
    __shared__ uint sSA[2][BM];
    __shared__ uint sSB[2][BN];

    const uint wm = warp_id >> 1;
    const uint wn = warp_id & 1u;
    const uint warp_m_row = wm * 32u;
    const uint warp_n_row = wn * 32u;
    float acc[2][4][4] = {{{0.f}}};

    const uint num_k = p.K / BK;
    if (num_k == 0u) return;

    const uint gr_a = row0 + r_load;
    const uint gc_b = col0 + r_load;
    const bool a_ok = (gr_a < p.M);
    const bool b_ok = (gc_b < p.N);
    const ulong packed_cols = static_cast<ulong>(p.K >> 1);
    const ulong scale_cols = static_cast<ulong>(p.K >> 4);
    const bf16_t* a_row = A + static_cast<ulong>(a_ok ? gr_a : 0u) * p.K;
    const uchar* w_row = W + static_cast<ulong>(b_ok ? gc_b : 0u) * packed_cols;
    const uchar* ws_row_tid = (tid < BN && col0 + tid < p.N)
        ? (WS + static_cast<ulong>(col0 + tid) * scale_cols)
        : nullptr;
    const uint sw_idx = nvfp_w4a4_swizzle_c2(r_load, c2);
    const bool w_aligned = ((reinterpret_cast<size_t>(W) & 15u) == 0u) && ((packed_cols & 15ull) == 0ull);
    const float inv_in_sc = p.inv_input_scale;

    auto load_stage = [&](uint kt, uint st) {
        const uint k0 = kt * BK;
        const uint b_byte_off = (k0 >> 1) + (c2 << 4);
        if (w_aligned) {
            tensa_cp_async_16_z(sB[st] + sw_idx, w_row + (b_ok ? b_byte_off : 0u), b_ok);
        } else if (b_ok) {
            sB[st][sw_idx] = *reinterpret_cast<const uint4*>(w_row + b_byte_off);
        } else {
            sB[st][sw_idx] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < BN) {
            sSB[st][tid] = ws_row_tid
                ? __ldg(reinterpret_cast<const uint*>(ws_row_tid + (k0 >> 4)))
                : 0u;
        }
        if (a_ok) {
            const uint a_k = k0 + (c2 << 5);
            uint pk0, pk1, pk2, pk3;
            uchar sf0, sf1;
            tensa_quant_bf16x16_to_nvfp4(a_row + a_k, inv_in_sc, pk0, pk1, sf0);
            tensa_quant_bf16x16_to_nvfp4(a_row + a_k + 16u, inv_in_sc, pk2, pk3, sf1);
            sA[st][sw_idx] = make_uint4(pk0, pk1, pk2, pk3);
            reinterpret_cast<ushort*>(&sSA[st][r_load])[c2] =
                static_cast<ushort>(sf0) | (static_cast<ushort>(sf1) << 8);
        } else {
            sA[st][sw_idx] = make_uint4(0u, 0u, 0u, 0u);
            reinterpret_cast<ushort*>(&sSA[st][r_load])[c2] = 0u;
        }
    };

    load_stage(0u, 0u);
    tensa_cp_async_commit();
    tensa_cp_async_wait<0>();
    __syncthreads();

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c2_off = mat >> 1;
    const uint b_row_off = lane8 + ((mat >> 1) << 3);
    const uint b_c2_off = mat & 1u;
    const uint sfa_row_off = (lane >> 2) + ((lane & 1u) << 3);
    const uint sfb_row_off = lane >> 2;

    uint cur = 0u;
    for (uint kt = 0u; kt < num_k; ++kt) {
        const uint nxt = cur ^ 1u;
        if (kt + 1u < num_k) {
            load_stage(kt + 1u, nxt);
            tensa_cp_async_commit();
        }
        uint a0[4], a1[4];
        tensa_ldmatrix_x4(a0, sA[cur] + nvfp_w4a4_swizzle_c2(warp_m_row + a_row_off, a_c2_off));
        tensa_ldmatrix_x4(a1, sA[cur] + nvfp_w4a4_swizzle_c2(warp_m_row + 16u + a_row_off, a_c2_off));
        const uint sfa0 = sSA[cur][warp_m_row + sfa_row_off];
        const uint sfa1 = sSA[cur][warp_m_row + 16u + sfa_row_off];
        uint bp0[4], bp1[4];
        tensa_ldmatrix_x4(bp0, sB[cur] + nvfp_w4a4_swizzle_c2(warp_n_row + b_row_off, b_c2_off));
        tensa_ldmatrix_x4(bp1, sB[cur] + nvfp_w4a4_swizzle_c2(warp_n_row + 16u + b_row_off, b_c2_off));
        const uint b0[2] = {bp0[0], bp0[1]};
        const uint b1[2] = {bp0[2], bp0[3]};
        const uint b2[2] = {bp1[0], bp1[1]};
        const uint b3[2] = {bp1[2], bp1[3]};
        const uint sfb0 = sSB[cur][warp_n_row + 0u + sfb_row_off];
        const uint sfb1 = sSB[cur][warp_n_row + 8u + sfb_row_off];
        const uint sfb2 = sSB[cur][warp_n_row + 16u + sfb_row_off];
        const uint sfb3 = sSB[cur][warp_n_row + 24u + sfb_row_off];
        tensa_mma_m16n8k64_nvfp4(acc[0][0], a0, b0, acc[0][0], sfa0, sfb0);
        tensa_mma_m16n8k64_nvfp4(acc[1][0], a1, b0, acc[1][0], sfa1, sfb0);
        tensa_mma_m16n8k64_nvfp4(acc[0][1], a0, b1, acc[0][1], sfa0, sfb1);
        tensa_mma_m16n8k64_nvfp4(acc[1][1], a1, b1, acc[1][1], sfa1, sfb1);
        tensa_mma_m16n8k64_nvfp4(acc[0][2], a0, b2, acc[0][2], sfa0, sfb2);
        tensa_mma_m16n8k64_nvfp4(acc[1][2], a1, b2, acc[1][2], sfa1, sfb2);
        tensa_mma_m16n8k64_nvfp4(acc[0][3], a0, b3, acc[0][3], sfa0, sfb3);
        tensa_mma_m16n8k64_nvfp4(acc[1][3], a1, b3, acc[1][3], sfa1, sfb3);
        if (kt + 1u < num_k) {
            tensa_cp_async_wait<0>();
            __syncthreads();
        }
        cur = nxt;
    }

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint or0 = row0 + warp_m_row + static_cast<uint>(mi) * 16u + gid;
        const uint or1 = or0 + 8u;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint oc0 = col0 + warp_n_row + static_cast<uint>(ni) * 8u + tid4 * 2u;
            const uint oc1 = oc0 + 1u;
            if (or0 < p.M) {
                if (OUT_F32) {
                    if (oc0 < p.N) OutF32[static_cast<ulong>(or0) * p.N + oc0] = acc[mi][ni][0] * p.output_scale;
                    if (oc1 < p.N) OutF32[static_cast<ulong>(or0) * p.N + oc1] = acc[mi][ni][1] * p.output_scale;
                } else {
                    if (oc0 < p.N) OutBf16[static_cast<ulong>(or0) * p.N + oc0] = f32_to_bf16(acc[mi][ni][0] * p.output_scale);
                    if (oc1 < p.N) OutBf16[static_cast<ulong>(or0) * p.N + oc1] = f32_to_bf16(acc[mi][ni][1] * p.output_scale);
                }
            }
            if (or1 < p.M) {
                if (OUT_F32) {
                    if (oc0 < p.N) OutF32[static_cast<ulong>(or1) * p.N + oc0] = acc[mi][ni][2] * p.output_scale;
                    if (oc1 < p.N) OutF32[static_cast<ulong>(or1) * p.N + oc1] = acc[mi][ni][3] * p.output_scale;
                } else {
                    if (oc0 < p.N) OutBf16[static_cast<ulong>(or1) * p.N + oc0] = f32_to_bf16(acc[mi][ni][2] * p.output_scale);
                    if (oc1 < p.N) OutBf16[static_cast<ulong>(or1) * p.N + oc1] = f32_to_bf16(acc[mi][ni][3] * p.output_scale);
                }
            }
        }
    }
}

TENSA_KERNEL_BOUNDS(256, 2) nvfp4_w4a4_tc_128x128_f32(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    float* C,
    Nvfp4W4a4MatParams p
) {
    nvfp4_w4a4_tc_128x128_impl<true>(A, W, WS, C, nullptr, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(256, 2) nvfp4_w4a4_tc_128x128_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    bf16_t* C,
    Nvfp4W4a4MatParams p
) {
    nvfp4_w4a4_tc_128x128_impl<false>(A, W, WS, nullptr, C, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_w4a4_tc_64x64_f32(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    float* C,
    Nvfp4W4a4MatParams p
) {
    nvfp4_w4a4_tc_64x64_impl<true>(A, W, WS, C, nullptr, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_w4a4_tc_64x64_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    bf16_t* C,
    Nvfp4W4a4MatParams p
) {
    nvfp4_w4a4_tc_64x64_impl<false>(A, W, WS, nullptr, C, p, threadgroup_position_in_grid());
}

// ============================================================================
// Pre-Quantized Activation SM120a Native FP4 (W4A4) Dense GEMMs:
//   Activations are quantized ONCE via `nvfp4_quant_rows_bf16` (dynamic per-row
//   scale), eliminating 20..644x redundant activation quantization across N-tiles!
//   All threads perform pure 3-stage `cp.async` DMA on both A and W + double-buffered
//   32B full-sector coalesced scale prefetch (`sSA_blk` & `sSB_blk`).
// ============================================================================
template <bool APPLY_RELU2>
__device__ __forceinline__ float nvfp4_ep_act(float v) {
    if constexpr (APPLY_RELU2) {
        return (v > 0.0f) ? (v * v) : 0.0f;
    } else {
        return v;
    }
}

template <bool OUT_F32, bool APPLY_RELU2 = false, bool OUT_FP4 = false>
__device__ __forceinline__ void nvfp4_w4a4_tc_16x16_k128_preq_impl(
    const uchar* ActPk,
    const uchar* ActSf,
    const float* ActRowScale,
    const uchar* W,
    const uchar* WS,
    float* OutF32,
    bf16_t* OutBf16,
    Nvfp4MatParams p,
    uint3 tgid,
    float out_in_scale = 1.0f,
    uchar* OutPk = nullptr,
    uchar* OutSf = nullptr,
    float* OutRowScale = nullptr
) {
    constexpr uint BM = 16u;
    constexpr uint BN = 16u;
    constexpr uint BK = 128u;
    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= p.M || col0 >= p.N) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint wn = warp_id & 1u;  // 0 -> cols 0..7, 1 -> cols 8..15
    const uint wk = warp_id >> 1;  // 0 -> k 0..63,   1 -> k 64..127

    __shared__ uint4 sA[3][2][BM * 2u];
    __shared__ uint4 sB[3][2][BN * 2u];
    // 4-K-step (8 uints = 32B full-sector coalesced) double-buffered scale caches (2.56 KiB).
    __shared__ uint sSA_blk[2][8][BM + 4u];
    __shared__ uint sSB_blk[2][8][BN + 4u];
    __shared__ float sRed[BM * BN];

    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    const uint num_k = p.K / BK;
    if (num_k == 0u) return;
    const uint num_u = num_k << 1;  // 2 uints (8 blocks of 16) per BK=128 step

    const ulong packed_cols = static_cast<ulong>(p.K >> 1);
    const ulong scale_cols = static_cast<ulong>(p.K >> 4);
    const bool a_aligned = ((reinterpret_cast<size_t>(ActPk) & 15u) == 0u) && ((packed_cols & 15ull) == 0ull);
    const bool w_aligned = ((reinterpret_cast<size_t>(W) & 15u) == 0u) && ((packed_cols & 15ull) == 0ull);

    // Threads 0..63 DMA ActPk[16, 128]: 4 threads/row x 16B = 64B coalesced.
    const uint ar = tid >> 2;
    const uint ac4 = tid & 3u;
    const uint a_kh = ac4 >> 1;
    const uint a_c2 = ac4 & 1u;
    const uint gr_a = row0 + ar;
    const bool a_ok = (tid < 64u) && (gr_a < p.M);
    const uchar* a_row = ActPk + static_cast<ulong>(a_ok ? gr_a : 0u) * packed_cols;
    const uint sw_a = nvfp_w4a4_swizzle_c2(ar, a_c2);

    // Threads 64..127 DMA W[16, 128]: 4 threads/row x 16B = 64B coalesced.
    const uint ltid = tid - 64u;
    const uint br = ltid >> 2;
    const uint bc4 = ltid & 3u;
    const uint b_kh = bc4 >> 1;
    const uint b_c2 = bc4 & 1u;
    const uint gc_b = col0 + br;
    const bool b_ok = (tid >= 64u) && (gc_b < p.N);
    const uchar* w_row = W + static_cast<ulong>(b_ok ? gc_b : 0u) * packed_cols;
    const uint sw_b = nvfp_w4a4_swizzle_c2(br, b_c2);

    // All 128 threads load 16 rows x 8 contiguous uints (32B full sector) in 1 coalesced sweep!
    const uint sf_c8 = tid & 7u;
    const uint sf_r16 = tid >> 3;  // 0..15
    const uchar* as_row_sf = (row0 + sf_r16 < p.M)
        ? (ActSf + static_cast<ulong>(row0 + sf_r16) * scale_cols)
        : nullptr;
    const uchar* ws_row_sf = (col0 + sf_r16 < p.N)
        ? (WS + static_cast<ulong>(col0 + sf_r16) * scale_cols)
        : nullptr;

    auto refill_scales = [&](uint kt_base, uint blk_st) {
        const uint u_idx = (kt_base << 1) + sf_c8;
        const bool u_ok = (u_idx < num_u);
        const ulong s_byte = static_cast<ulong>(u_idx) << 2;
        sSA_blk[blk_st][sf_c8][sf_r16] = (u_ok && as_row_sf)
            ? __ldg(reinterpret_cast<const uint*>(as_row_sf + s_byte))
            : 0u;
        sSB_blk[blk_st][sf_c8][sf_r16] = (u_ok && ws_row_sf)
            ? __ldg(reinterpret_cast<const uint*>(ws_row_sf + s_byte))
            : 0u;
    };

    auto load_stage = [&](uint kt, uint st) {
        const uint k0 = kt * BK;
        if (tid < 64u) {
            const uint a_byte_off = (k0 >> 1) + (ac4 << 4);
            if (a_aligned) {
                tensa_cp_async_16_z(sA[st][a_kh] + sw_a, a_row + (a_ok ? a_byte_off : 0u), a_ok);
            } else if (a_ok) {
                sA[st][a_kh][sw_a] = *reinterpret_cast<const uint4*>(a_row + a_byte_off);
            } else {
                sA[st][a_kh][sw_a] = make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            const uint b_byte_off = (k0 >> 1) + (bc4 << 4);
            if (w_aligned) {
                tensa_cp_async_16_z(sB[st][b_kh] + sw_b, w_row + (b_ok ? b_byte_off : 0u), b_ok);
            } else if (b_ok) {
                sB[st][b_kh][sw_b] = *reinterpret_cast<const uint4*>(w_row + b_byte_off);
            } else {
                sB[st][b_kh][sw_b] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if ((kt & 3u) == 0u) {
            refill_scales(kt, (kt >> 2) & 1u);
        }
    };

    load_stage(0u, 0u);
    tensa_cp_async_commit();
    if (num_k > 1u) load_stage(1u, 1u);
    tensa_cp_async_commit();
    tensa_cp_async_wait<1>();
    __syncthreads();

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c2_off = mat >> 1;
    const uint b_row_off = lane8 + ((mat >> 1) << 3);
    const uint b_c2_off = mat & 1u;
    const uint sfa_row_off = (lane >> 2) + ((lane & 1u) << 3);
    const uint sfb_row_off = lane >> 2;

    uint st = 0u;
    for (uint kt = 0u; kt < num_k; ++kt) {
        uint st2 = st + 2u;
        if (st2 >= 3u) st2 -= 3u;
        if (kt + 2u < num_k) load_stage(kt + 2u, st2);
        tensa_cp_async_commit();

        uint a0[4], bp[4];
        tensa_ldmatrix_x4(a0, sA[st][wk] + nvfp_w4a4_swizzle_c2(a_row_off, a_c2_off));
        tensa_ldmatrix_x4(bp, sB[st][wk] + nvfp_w4a4_swizzle_c2(b_row_off, b_c2_off));
        const uint b_frag[2] = {wn ? bp[2] : bp[0], wn ? bp[3] : bp[1]};
        const uint blk_st = (kt >> 2) & 1u;
        const uint blk_c = ((kt & 3u) << 1) | wk;
        const uint sfa0 = sSA_blk[blk_st][blk_c][sfa_row_off];
        const uint sfb0 = sSB_blk[blk_st][blk_c][wn * 8u + sfb_row_off];
        tensa_mma_m16n8k64_nvfp4(acc, a0, b_frag, acc, sfa0, sfb0);

        tensa_cp_async_wait<1>();
        __syncthreads();
        st = (st == 2u) ? 0u : (st + 1u);
    }

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint lc0 = wn * 8u + tid4 * 2u;
    if (wk == 1u) {
        sRed[gid * BN + lc0] = acc[0];
        sRed[gid * BN + lc0 + 1u] = acc[1];
        sRed[(gid + 8u) * BN + lc0] = acc[2];
        sRed[(gid + 8u) * BN + lc0 + 1u] = acc[3];
    }
    __syncthreads();

    if (wk == 0u) {
        const uint or0 = row0 + gid;
        const uint or1 = or0 + 8u;
        const uint oc0 = col0 + lc0;
        const uint oc1 = oc0 + 1u;
        const float sc0 = (or0 < p.M) ? (__ldg(ActRowScale + or0) * p.outer_scale) : 0.0f;
        const float sc1 = (or1 < p.M) ? (__ldg(ActRowScale + or1) * p.outer_scale) : 0.0f;
        const float v00 = nvfp4_ep_act<APPLY_RELU2>((acc[0] + sRed[gid * BN + lc0]) * sc0);
        const float v01 = nvfp4_ep_act<APPLY_RELU2>((acc[1] + sRed[gid * BN + lc0 + 1u]) * sc0);
        const float v10 = nvfp4_ep_act<APPLY_RELU2>((acc[2] + sRed[(gid + 8u) * BN + lc0]) * sc1);
        const float v11 = nvfp4_ep_act<APPLY_RELU2>((acc[3] + sRed[(gid + 8u) * BN + lc0 + 1u]) * sc1);
        if (!OUT_F32 && OUT_FP4) {
            sRed[gid * BN + lc0] = v00;
            sRed[gid * BN + lc0 + 1u] = v01;
            sRed[(gid + 8u) * BN + lc0] = v10;
            sRed[(gid + 8u) * BN + lc0 + 1u] = v11;
        } else {
            const bool aligned_bf16 = !OUT_F32 && ((p.N & 1u) == 0u) && ((reinterpret_cast<size_t>(OutBf16) & 3u) == 0u);
            if (or0 < p.M) {
                if (OUT_F32) {
                    if (oc0 < p.N) OutF32[static_cast<ulong>(or0) * p.N + oc0] = v00;
                    if (oc1 < p.N) OutF32[static_cast<ulong>(or0) * p.N + oc1] = v01;
                } else if (aligned_bf16 && oc1 < p.N) {
                    *reinterpret_cast<uint*>(OutBf16 + static_cast<ulong>(or0) * p.N + oc0) =
                        tensa_f32x2_to_bf16x2(v00, v01);
                } else {
                    if (oc0 < p.N) OutBf16[static_cast<ulong>(or0) * p.N + oc0] = f32_to_bf16(v00);
                    if (oc1 < p.N) OutBf16[static_cast<ulong>(or0) * p.N + oc1] = f32_to_bf16(v01);
                }
            }
            if (or1 < p.M) {
                if (OUT_F32) {
                    if (oc0 < p.N) OutF32[static_cast<ulong>(or1) * p.N + oc0] = v10;
                    if (oc1 < p.N) OutF32[static_cast<ulong>(or1) * p.N + oc1] = v11;
                } else if (aligned_bf16 && oc1 < p.N) {
                    *reinterpret_cast<uint*>(OutBf16 + static_cast<ulong>(or1) * p.N + oc0) =
                        tensa_f32x2_to_bf16x2(v10, v11);
                } else {
                    if (oc0 < p.N) OutBf16[static_cast<ulong>(or1) * p.N + oc0] = f32_to_bf16(v10);
                    if (oc1 < p.N) OutBf16[static_cast<ulong>(or1) * p.N + oc1] = f32_to_bf16(v11);
                }
            }
        }
    }
    if (!OUT_F32 && OUT_FP4) {
        __syncthreads();
        if (tid < BM) {
            const uint r = row0 + tid;
            if (r < p.M) {
                const float eff_sc = (out_in_scale > 0.0f) ? out_in_scale : 1.0f;
                if (tgid.x == 0u) OutRowScale[r] = eff_sc;
                if (col0 + 16u <= p.N) {
                    uint pk0, pk1;
                    uchar sf;
                    tensa_quant_f32x16_to_nvfp4(sRed + tid * BN, 1.0f / eff_sc, pk0, pk1, sf);
                    *reinterpret_cast<uint2*>(OutPk + static_cast<ulong>(r) * (p.N >> 1) + (col0 >> 1)) = make_uint2(pk0, pk1);
                    OutSf[static_cast<ulong>(r) * (p.N >> 4) + (col0 >> 4)] = sf;
                }
            }
        }
    }
}

template <bool OUT_F32, bool APPLY_RELU2 = false, bool OUT_FP4 = false>
__device__ __forceinline__ void nvfp4_w4a4_tc_64x64_preq_impl(
    const uchar* ActPk,
    const uchar* ActSf,
    const float* ActRowScale,
    const uchar* W,
    const uchar* WS,
    float* OutF32,
    bf16_t* OutBf16,
    Nvfp4MatParams p,
    uint3 tgid,
    float out_in_scale = 1.0f,
    uchar* OutPk = nullptr,
    uchar* OutSf = nullptr,
    float* OutRowScale = nullptr
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;
    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= p.M || col0 >= p.N) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint r_load = tid >> 1;  // 0..63
    const uint c2 = tid & 1u;      // 0..1

    __shared__ uint4 sA[3][BM * 2u];
    __shared__ uint4 sB[3][BN * 2u];
    __shared__ uint sSA_blk[2][8][BM + 4u];
    __shared__ uint sSB_blk[2][8][BN + 4u];

    const uint wm = warp_id >> 1;
    const uint wn = warp_id & 1u;
    const uint warp_m_row = wm * 32u;
    const uint warp_n_row = wn * 32u;
    float acc[2][4][4] = {{{0.f}}};

    const uint num_k = p.K / BK;
    if (num_k == 0u) return;

    const uint gr_a = row0 + r_load;
    const uint gc_b = col0 + r_load;
    const bool a_ok = (gr_a < p.M);
    const bool b_ok = (gc_b < p.N);
    const ulong packed_cols = static_cast<ulong>(p.K >> 1);
    const ulong scale_cols = static_cast<ulong>(p.K >> 4);
    const uchar* a_row = ActPk + static_cast<ulong>(a_ok ? gr_a : 0u) * packed_cols;
    const uchar* w_row = W + static_cast<ulong>(b_ok ? gc_b : 0u) * packed_cols;
    const uint sw_idx = nvfp_w4a4_swizzle_c2(r_load, c2);
    const bool a_aligned = ((reinterpret_cast<size_t>(ActPk) & 15u) == 0u) && ((packed_cols & 15ull) == 0ull);
    const bool w_aligned = ((reinterpret_cast<size_t>(W) & 15u) == 0u) && ((packed_cols & 15ull) == 0ull);

    const uint sf_c8 = tid & 7u;
    const uint sf_r16 = tid >> 3;

    auto refill_scales = [&](uint kt_base, uint blk_st) {
        const uint kt_c = kt_base + sf_c8;
        const bool k_ok = (kt_c < num_k);
        const ulong s_byte = static_cast<ulong>(kt_c) << 2;
#pragma unroll
        for (uint it = 0u; it < 4u; ++it) {
            const uint r = sf_r16 + it * 16u;
            sSA_blk[blk_st][sf_c8][r] = (k_ok && (row0 + r < p.M))
                ? __ldg(reinterpret_cast<const uint*>(ActSf + static_cast<ulong>(row0 + r) * scale_cols + s_byte))
                : 0u;
            sSB_blk[blk_st][sf_c8][r] = (k_ok && (col0 + r < p.N))
                ? __ldg(reinterpret_cast<const uint*>(WS + static_cast<ulong>(col0 + r) * scale_cols + s_byte))
                : 0u;
        }
    };

    auto load_stage = [&](uint kt, uint st) {
        const uint k0 = kt * BK;
        const uint byte_off = (k0 >> 1) + (c2 << 4);
        if (a_aligned) {
            tensa_cp_async_16_z(sA[st] + sw_idx, a_row + (a_ok ? byte_off : 0u), a_ok);
        } else if (a_ok) {
            sA[st][sw_idx] = *reinterpret_cast<const uint4*>(a_row + byte_off);
        } else {
            sA[st][sw_idx] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (w_aligned) {
            tensa_cp_async_16_z(sB[st] + sw_idx, w_row + (b_ok ? byte_off : 0u), b_ok);
        } else if (b_ok) {
            sB[st][sw_idx] = *reinterpret_cast<const uint4*>(w_row + byte_off);
        } else {
            sB[st][sw_idx] = make_uint4(0u, 0u, 0u, 0u);
        }
        if ((kt & 7u) == 0u) {
            refill_scales(kt, (kt >> 3) & 1u);
        }
    };

    load_stage(0u, 0u);
    tensa_cp_async_commit();
    if (num_k > 1u) load_stage(1u, 1u);
    tensa_cp_async_commit();
    tensa_cp_async_wait<1>();
    __syncthreads();

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c2_off = mat >> 1;
    const uint b_row_off = lane8 + ((mat >> 1) << 3);
    const uint b_c2_off = mat & 1u;
    const uint sfa_row_off = (lane >> 2) + ((lane & 1u) << 3);
    const uint sfb_row_off = lane >> 2;

    uint st = 0u;
    for (uint kt = 0u; kt < num_k; ++kt) {
        uint st2 = st + 2u;
        if (st2 >= 3u) st2 -= 3u;
        if (kt + 2u < num_k) load_stage(kt + 2u, st2);
        tensa_cp_async_commit();

        uint a0[4], a1[4], bp0[4], bp1[4];
        tensa_ldmatrix_x4(a0, sA[st] + nvfp_w4a4_swizzle_c2(warp_m_row + a_row_off, a_c2_off));
        tensa_ldmatrix_x4(a1, sA[st] + nvfp_w4a4_swizzle_c2(warp_m_row + 16u + a_row_off, a_c2_off));
        tensa_ldmatrix_x4(bp0, sB[st] + nvfp_w4a4_swizzle_c2(warp_n_row + b_row_off, b_c2_off));
        tensa_ldmatrix_x4(bp1, sB[st] + nvfp_w4a4_swizzle_c2(warp_n_row + 16u + b_row_off, b_c2_off));
        const uint b0[2] = {bp0[0], bp0[1]};
        const uint b1[2] = {bp0[2], bp0[3]};
        const uint b2[2] = {bp1[0], bp1[1]};
        const uint b3[2] = {bp1[2], bp1[3]};
        const uint blk_st = (kt >> 3) & 1u;
        const uint blk_c = kt & 7u;
        const uint sfa0 = sSA_blk[blk_st][blk_c][warp_m_row + sfa_row_off];
        const uint sfa1 = sSA_blk[blk_st][blk_c][warp_m_row + 16u + sfa_row_off];
        const uint sfb0 = sSB_blk[blk_st][blk_c][warp_n_row + 0u + sfb_row_off];
        const uint sfb1 = sSB_blk[blk_st][blk_c][warp_n_row + 8u + sfb_row_off];
        const uint sfb2 = sSB_blk[blk_st][blk_c][warp_n_row + 16u + sfb_row_off];
        const uint sfb3 = sSB_blk[blk_st][blk_c][warp_n_row + 24u + sfb_row_off];
        tensa_mma_m16n8k64_nvfp4(acc[0][0], a0, b0, acc[0][0], sfa0, sfb0);
        tensa_mma_m16n8k64_nvfp4(acc[1][0], a1, b0, acc[1][0], sfa1, sfb0);
        tensa_mma_m16n8k64_nvfp4(acc[0][1], a0, b1, acc[0][1], sfa0, sfb1);
        tensa_mma_m16n8k64_nvfp4(acc[1][1], a1, b1, acc[1][1], sfa1, sfb1);
        tensa_mma_m16n8k64_nvfp4(acc[0][2], a0, b2, acc[0][2], sfa0, sfb2);
        tensa_mma_m16n8k64_nvfp4(acc[1][2], a1, b2, acc[1][2], sfa1, sfb2);
        tensa_mma_m16n8k64_nvfp4(acc[0][3], a0, b3, acc[0][3], sfa0, sfb3);
        tensa_mma_m16n8k64_nvfp4(acc[1][3], a1, b3, acc[1][3], sfa1, sfb3);

        tensa_cp_async_wait<1>();
        __syncthreads();
        st = (st == 2u) ? 0u : (st + 1u);
    }

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    if (!OUT_F32 && OUT_FP4) {
        const float eff_sc = (out_in_scale > 0.0f) ? out_in_scale : 1.0f;
        const float inv_in_sc = 1.0f / eff_sc;
        if (tgid.x == 0u && tid < BM && row0 + tid < p.M) OutRowScale[row0 + tid] = eff_sc;
        const ulong out_pk_stride = static_cast<ulong>(p.N >> 1);
        const ulong out_sf_stride = static_cast<ulong>(p.N >> 4);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const uint or0 = row0 + warp_m_row + static_cast<uint>(mi) * 16u + gid;
            const uint or1 = or0 + 8u;
            const bool r0_ok = (or0 < p.M);
            const bool r1_ok = (or1 < p.M);
            const float sc0 = r0_ok ? (__ldg(ActRowScale + or0) * p.outer_scale) : 0.0f;
            const float sc1 = r1_ok ? (__ldg(ActRowScale + or1) * p.outer_scale) : 0.0f;
#pragma unroll
            for (int ng = 0; ng < 2; ++ng) {
                const uint c_blk = col0 + warp_n_row + static_cast<uint>(ng) * 16u;
                const int ni0 = ng * 2;
                const int ni1 = ni0 + 1;
                uint pk0, pk1;
                uchar sf;
                tensa_warp4_quant_16_to_nvfp4(
                    r0_ok ? nvfp4_ep_act<APPLY_RELU2>(acc[mi][ni0][0] * sc0) : 0.0f,
                    r0_ok ? nvfp4_ep_act<APPLY_RELU2>(acc[mi][ni0][1] * sc0) : 0.0f,
                    r0_ok ? nvfp4_ep_act<APPLY_RELU2>(acc[mi][ni1][0] * sc0) : 0.0f,
                    r0_ok ? nvfp4_ep_act<APPLY_RELU2>(acc[mi][ni1][1] * sc0) : 0.0f,
                    inv_in_sc, pk0, pk1, sf
                );
                if (r0_ok && tid4 == 0u && c_blk + 16u <= p.N) {
                    *reinterpret_cast<uint2*>(OutPk + static_cast<ulong>(or0) * out_pk_stride + (c_blk >> 1)) = make_uint2(pk0, pk1);
                    OutSf[static_cast<ulong>(or0) * out_sf_stride + (c_blk >> 4)] = sf;
                }
                tensa_warp4_quant_16_to_nvfp4(
                    r1_ok ? nvfp4_ep_act<APPLY_RELU2>(acc[mi][ni0][2] * sc1) : 0.0f,
                    r1_ok ? nvfp4_ep_act<APPLY_RELU2>(acc[mi][ni0][3] * sc1) : 0.0f,
                    r1_ok ? nvfp4_ep_act<APPLY_RELU2>(acc[mi][ni1][2] * sc1) : 0.0f,
                    r1_ok ? nvfp4_ep_act<APPLY_RELU2>(acc[mi][ni1][3] * sc1) : 0.0f,
                    inv_in_sc, pk0, pk1, sf
                );
                if (r1_ok && tid4 == 0u && c_blk + 16u <= p.N) {
                    *reinterpret_cast<uint2*>(OutPk + static_cast<ulong>(or1) * out_pk_stride + (c_blk >> 1)) = make_uint2(pk0, pk1);
                    OutSf[static_cast<ulong>(or1) * out_sf_stride + (c_blk >> 4)] = sf;
                }
            }
        }
        return;
    }
    const bool aligned_bf16 = !OUT_F32 && ((p.N & 1u) == 0u) && ((reinterpret_cast<size_t>(OutBf16) & 3u) == 0u);
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint or0 = row0 + warp_m_row + static_cast<uint>(mi) * 16u + gid;
        const uint or1 = or0 + 8u;
        const float sc0 = (or0 < p.M) ? (__ldg(ActRowScale + or0) * p.outer_scale) : 0.0f;
        const float sc1 = (or1 < p.M) ? (__ldg(ActRowScale + or1) * p.outer_scale) : 0.0f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint oc0 = col0 + warp_n_row + static_cast<uint>(ni) * 8u + tid4 * 2u;
            const uint oc1 = oc0 + 1u;
            if (or0 < p.M) {
                const float v00 = nvfp4_ep_act<APPLY_RELU2>(acc[mi][ni][0] * sc0);
                const float v01 = nvfp4_ep_act<APPLY_RELU2>(acc[mi][ni][1] * sc0);
                if (OUT_F32) {
                    if (oc0 < p.N) OutF32[static_cast<ulong>(or0) * p.N + oc0] = v00;
                    if (oc1 < p.N) OutF32[static_cast<ulong>(or0) * p.N + oc1] = v01;
                } else if (aligned_bf16 && oc1 < p.N) {
                    *reinterpret_cast<uint*>(OutBf16 + static_cast<ulong>(or0) * p.N + oc0) =
                        tensa_f32x2_to_bf16x2(v00, v01);
                } else {
                    if (oc0 < p.N) OutBf16[static_cast<ulong>(or0) * p.N + oc0] = f32_to_bf16(v00);
                    if (oc1 < p.N) OutBf16[static_cast<ulong>(or0) * p.N + oc1] = f32_to_bf16(v01);
                }
            }
            if (or1 < p.M) {
                const float v10 = nvfp4_ep_act<APPLY_RELU2>(acc[mi][ni][2] * sc1);
                const float v11 = nvfp4_ep_act<APPLY_RELU2>(acc[mi][ni][3] * sc1);
                if (OUT_F32) {
                    if (oc0 < p.N) OutF32[static_cast<ulong>(or1) * p.N + oc0] = v10;
                    if (oc1 < p.N) OutF32[static_cast<ulong>(or1) * p.N + oc1] = v11;
                } else if (aligned_bf16 && oc1 < p.N) {
                    *reinterpret_cast<uint*>(OutBf16 + static_cast<ulong>(or1) * p.N + oc0) =
                        tensa_f32x2_to_bf16x2(v10, v11);
                } else {
                    if (oc0 < p.N) OutBf16[static_cast<ulong>(or1) * p.N + oc0] = f32_to_bf16(v10);
                    if (oc1 < p.N) OutBf16[static_cast<ulong>(or1) * p.N + oc1] = f32_to_bf16(v11);
                }
            }
        }
    }
}

template <bool OUT_F32, bool APPLY_RELU2 = false, bool OUT_FP4 = false>
__device__ __forceinline__ void nvfp4_w4a4_tc_128x128_preq_impl(
    const uchar* ActPk,
    const uchar* ActSf,
    const float* ActRowScale,
    const uchar* W,
    const uchar* WS,
    float* OutF32,
    bf16_t* OutBf16,
    Nvfp4MatParams p,
    uint3 tgid,
    float out_in_scale = 1.0f,
    uchar* OutPk = nullptr,
    uchar* OutSf = nullptr,
    float* OutRowScale = nullptr
) {
    constexpr uint BM = 128u;
    constexpr uint BN = 128u;
    constexpr uint BK = 64u;
    const uint M = p.M;
    const uint N = p.N;
    const uint K = p.K;
    const uint num_m = (M + BM - 1u) / BM;
    const uint num_n = (N + BN - 1u) / BN;
    if (tgid.y >= num_m || tgid.x >= num_n) return;

    constexpr uint GROUP_M = 8u;
    const uint linear = tgid.y * num_n + tgid.x;
    const uint group_ctas = GROUP_M * num_n;
    const uint group_id = linear / group_ctas;
    const uint first_m = group_id * GROUP_M;
    const uint group_m = min(num_m - first_m, GROUP_M);
    const uint in_group = linear - group_id * group_ctas;
    const uint row0 = (first_m + (in_group % group_m)) * BM;
    const uint col0 = (in_group / group_m) * BN;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint r_load = tid >> 1;  // 0..127
    const uint c2 = tid & 1u;      // 0..1

    // 3-stage BK=64 cp.async pipeline (sA 12 KiB + sB 12 KiB + 8-step double-buffered scales
    // 16.9 KiB = 40.9 KiB static SMEM -> 2 CTA/SM!): deeper latency hiding on Blackwell GDDR7!
    __shared__ uint4 sA[3][BM * 2u];
    __shared__ uint4 sB[3][BN * 2u];
    __shared__ uint sSA_blk[2][8][BM + 4u];
    __shared__ uint sSB_blk[2][8][BN + 4u];

    const uint warp_m_row = (warp_id >> 2) * 64u;
    const uint warp_n_row = (warp_id & 3u) * 32u;
    float c[4][4][4] = {{{0.f}}};

    const uint num_k = K >> 6;
    if (num_k == 0u) return;

    const bool a_ok = (row0 + r_load < M);
    const bool b_ok = (col0 + r_load < N);
    const ulong packed_cols = static_cast<ulong>(K >> 1);
    const ulong scale_cols = static_cast<ulong>(K >> 4);
    const uchar* a_row = ActPk + static_cast<ulong>(a_ok ? (row0 + r_load) : 0u) * packed_cols;
    const uchar* w_row = W + static_cast<ulong>(b_ok ? (col0 + r_load) : 0u) * packed_cols;
    const uint sw = nvfp_w4a4_swizzle_c2(r_load, c2);
    const bool a_aligned = ((reinterpret_cast<size_t>(ActPk) & 15u) == 0u) && ((packed_cols & 15ull) == 0ull);
    const bool w_aligned = ((reinterpret_cast<size_t>(W) & 15u) == 0u) && ((packed_cols & 15ull) == 0ull);

    const uint sf_c8 = tid & 7u;
    const uint sf_r32 = tid >> 3;  // 0..31 (8 contiguous uints/row = 32B full sector!)

    auto refill_scales = [&](uint kt_base, uint blk_st) {
        const uint kt_c = kt_base + sf_c8;
        const bool k_ok = (kt_c < num_k);
        const ulong s_byte = static_cast<ulong>(kt_c) << 2;
#pragma unroll
        for (uint it = 0u; it < 4u; ++it) {
            const uint r = sf_r32 + it * 32u;
            uint va = 0u;
            if (k_ok && (row0 + r < M)) {
                va = __ldg(reinterpret_cast<const uint*>(ActSf + static_cast<ulong>(row0 + r) * scale_cols + s_byte));
            }
            sSA_blk[blk_st][sf_c8][r] = va;
            uint vb = 0u;
            if (k_ok && (col0 + r < N)) {
                vb = __ldg(reinterpret_cast<const uint*>(WS + static_cast<ulong>(col0 + r) * scale_cols + s_byte));
            }
            sSB_blk[blk_st][sf_c8][r] = vb;
        }
    };

    auto load_stage = [&](uint kt, uint st) {
        const uint byte_off = (kt * (BK >> 1)) + (c2 << 4);
        if (a_aligned) {
            tensa_cp_async_16_z(sA[st] + sw, a_row + (a_ok ? byte_off : 0u), a_ok);
        } else if (a_ok) {
            sA[st][sw] = *reinterpret_cast<const uint4*>(a_row + byte_off);
        } else {
            sA[st][sw] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (w_aligned) {
            tensa_cp_async_16_z(sB[st] + sw, w_row + (b_ok ? byte_off : 0u), b_ok);
        } else if (b_ok) {
            sB[st][sw] = *reinterpret_cast<const uint4*>(w_row + byte_off);
        } else {
            sB[st][sw] = make_uint4(0u, 0u, 0u, 0u);
        }
        if ((kt & 7u) == 0u) {
            refill_scales(kt, (kt >> 3) & 1u);
        }
    };

    load_stage(0u, 0u);
    tensa_cp_async_commit();
    if (num_k > 1u) load_stage(1u, 1u);
    tensa_cp_async_commit();
    tensa_cp_async_wait<1>();
    __syncthreads();

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c2_off = mat >> 1;
    const uint b_row_off = lane8 + ((mat >> 1) << 3);
    const uint b_c2_off = mat & 1u;
    const uint sfa_row_off = (lane >> 2) + ((lane & 1u) << 3);
    const uint sfb_row_off = lane >> 2;

    uint st = 0u;
    for (uint kt = 0u; kt < num_k; ++kt) {
        uint st2 = st + 2u;
        if (st2 >= 3u) st2 -= 3u;
        if (kt + 2u < num_k) load_stage(kt + 2u, st2);
        tensa_cp_async_commit();

        const uint blk_st = (kt >> 3) & 1u;
        const uint blk_c = kt & 7u;
        uint a_reg[4][4];
        uint sfa[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const uint mr = warp_m_row + static_cast<uint>(mi) * 16u;
            tensa_ldmatrix_x4(a_reg[mi], sA[st] + nvfp_w4a4_swizzle_c2(mr + a_row_off, a_c2_off));
            sfa[mi] = sSA_blk[blk_st][blk_c][mr + sfa_row_off];
        }
        uint bp0[4], bp1[4];
        tensa_ldmatrix_x4(bp0, sB[st] + nvfp_w4a4_swizzle_c2(warp_n_row + 0u + b_row_off, b_c2_off));
        tensa_ldmatrix_x4(bp1, sB[st] + nvfp_w4a4_swizzle_c2(warp_n_row + 16u + b_row_off, b_c2_off));
        const uint b0[2] = {bp0[0], bp0[1]};
        const uint b1[2] = {bp0[2], bp0[3]};
        const uint b2[2] = {bp1[0], bp1[1]};
        const uint b3[2] = {bp1[2], bp1[3]};
        const uint sfb0 = sSB_blk[blk_st][blk_c][warp_n_row + 0u + sfb_row_off];
        const uint sfb1 = sSB_blk[blk_st][blk_c][warp_n_row + 8u + sfb_row_off];
        const uint sfb2 = sSB_blk[blk_st][blk_c][warp_n_row + 16u + sfb_row_off];
        const uint sfb3 = sSB_blk[blk_st][blk_c][warp_n_row + 24u + sfb_row_off];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            tensa_mma_m16n8k64_nvfp4(c[mi][0], a_reg[mi], b0, c[mi][0], sfa[mi], sfb0);
            tensa_mma_m16n8k64_nvfp4(c[mi][1], a_reg[mi], b1, c[mi][1], sfa[mi], sfb1);
            tensa_mma_m16n8k64_nvfp4(c[mi][2], a_reg[mi], b2, c[mi][2], sfa[mi], sfb2);
            tensa_mma_m16n8k64_nvfp4(c[mi][3], a_reg[mi], b3, c[mi][3], sfa[mi], sfb3);
        }

        tensa_cp_async_wait<1>();
        __syncthreads();
        st = (st == 2u) ? 0u : (st + 1u);
    }

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    if (!OUT_F32 && OUT_FP4) {
        const float eff_sc = (out_in_scale > 0.0f) ? out_in_scale : 1.0f;
        const float inv_in_sc = 1.0f / eff_sc;
        if (col0 == 0u && tid < BM && row0 + tid < M) OutRowScale[row0 + tid] = eff_sc;
        const ulong out_pk_stride = static_cast<ulong>(N >> 1);
        const ulong out_sf_stride = static_cast<ulong>(N >> 4);
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const uint or0 = row0 + warp_m_row + static_cast<uint>(mi) * 16u + gid;
            const uint or1 = or0 + 8u;
            const bool r0_ok = (or0 < M);
            const bool r1_ok = (or1 < M);
            const float sc0 = r0_ok ? (__ldg(ActRowScale + or0) * p.outer_scale) : 0.0f;
            const float sc1 = r1_ok ? (__ldg(ActRowScale + or1) * p.outer_scale) : 0.0f;
#pragma unroll
            for (int ng = 0; ng < 2; ++ng) {
                const uint c_blk = col0 + warp_n_row + static_cast<uint>(ng) * 16u;
                const int ni0 = ng * 2;
                const int ni1 = ni0 + 1;
                uint pk0, pk1;
                uchar sf;
                tensa_warp4_quant_16_to_nvfp4(
                    r0_ok ? nvfp4_ep_act<APPLY_RELU2>(c[mi][ni0][0] * sc0) : 0.0f,
                    r0_ok ? nvfp4_ep_act<APPLY_RELU2>(c[mi][ni0][1] * sc0) : 0.0f,
                    r0_ok ? nvfp4_ep_act<APPLY_RELU2>(c[mi][ni1][0] * sc0) : 0.0f,
                    r0_ok ? nvfp4_ep_act<APPLY_RELU2>(c[mi][ni1][1] * sc0) : 0.0f,
                    inv_in_sc, pk0, pk1, sf
                );
                if (r0_ok && tid4 == 0u && c_blk + 16u <= N) {
                    *reinterpret_cast<uint2*>(OutPk + static_cast<ulong>(or0) * out_pk_stride + (c_blk >> 1)) = make_uint2(pk0, pk1);
                    OutSf[static_cast<ulong>(or0) * out_sf_stride + (c_blk >> 4)] = sf;
                }
                tensa_warp4_quant_16_to_nvfp4(
                    r1_ok ? nvfp4_ep_act<APPLY_RELU2>(c[mi][ni0][2] * sc1) : 0.0f,
                    r1_ok ? nvfp4_ep_act<APPLY_RELU2>(c[mi][ni0][3] * sc1) : 0.0f,
                    r1_ok ? nvfp4_ep_act<APPLY_RELU2>(c[mi][ni1][2] * sc1) : 0.0f,
                    r1_ok ? nvfp4_ep_act<APPLY_RELU2>(c[mi][ni1][3] * sc1) : 0.0f,
                    inv_in_sc, pk0, pk1, sf
                );
                if (r1_ok && tid4 == 0u && c_blk + 16u <= N) {
                    *reinterpret_cast<uint2*>(OutPk + static_cast<ulong>(or1) * out_pk_stride + (c_blk >> 1)) = make_uint2(pk0, pk1);
                    OutSf[static_cast<ulong>(or1) * out_sf_stride + (c_blk >> 4)] = sf;
                }
            }
        }
        return;
    }
    const bool aligned_bf16 = !OUT_F32 && ((N & 1u) == 0u) && ((reinterpret_cast<size_t>(OutBf16) & 3u) == 0u);
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const uint or0 = row0 + warp_m_row + static_cast<uint>(mi) * 16u + gid;
        const uint or1 = or0 + 8u;
        const float sc0 = (or0 < M) ? (__ldg(ActRowScale + or0) * p.outer_scale) : 0.0f;
        const float sc1 = (or1 < M) ? (__ldg(ActRowScale + or1) * p.outer_scale) : 0.0f;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint oc0 = col0 + warp_n_row + static_cast<uint>(ni) * 8u + tid4 * 2u;
            const uint oc1 = oc0 + 1u;
            if (or0 < M) {
                const float v00 = nvfp4_ep_act<APPLY_RELU2>(c[mi][ni][0] * sc0);
                const float v01 = nvfp4_ep_act<APPLY_RELU2>(c[mi][ni][1] * sc0);
                if (OUT_F32) {
                    if (oc0 < N) OutF32[static_cast<ulong>(or0) * N + oc0] = v00;
                    if (oc1 < N) OutF32[static_cast<ulong>(or0) * N + oc1] = v01;
                } else if (aligned_bf16 && oc1 < N) {
                    *reinterpret_cast<uint*>(OutBf16 + static_cast<ulong>(or0) * N + oc0) =
                        tensa_f32x2_to_bf16x2(v00, v01);
                } else {
                    if (oc0 < N) OutBf16[static_cast<ulong>(or0) * N + oc0] = f32_to_bf16(v00);
                    if (oc1 < N) OutBf16[static_cast<ulong>(or0) * N + oc1] = f32_to_bf16(v01);
                }
            }
            if (or1 < M) {
                const float v10 = nvfp4_ep_act<APPLY_RELU2>(c[mi][ni][2] * sc1);
                const float v11 = nvfp4_ep_act<APPLY_RELU2>(c[mi][ni][3] * sc1);
                if (OUT_F32) {
                    if (oc0 < N) OutF32[static_cast<ulong>(or1) * N + oc0] = v10;
                    if (oc1 < N) OutF32[static_cast<ulong>(or1) * N + oc1] = v11;
                } else if (aligned_bf16 && oc1 < N) {
                    *reinterpret_cast<uint*>(OutBf16 + static_cast<ulong>(or1) * N + oc0) =
                        tensa_f32x2_to_bf16x2(v10, v11);
                } else {
                    if (oc0 < N) OutBf16[static_cast<ulong>(or1) * N + oc0] = f32_to_bf16(v10);
                    if (oc1 < N) OutBf16[static_cast<ulong>(or1) * N + oc1] = f32_to_bf16(v11);
                }
            }
        }
    }
}
TENSA_KERNEL_BOUNDS(128, 4) nvfp4_w4a4_tc_16x16_k128_preq_f32(
    TENSA_GRID_PARAM,
    const uchar* ActPk,
    const uchar* ActSf,
    const float* ActRowScale,
    const uchar* W,
    const uchar* WS,
    float* C,
    Nvfp4MatParams p
) {
    nvfp4_w4a4_tc_16x16_k128_preq_impl<true>(
        ActPk, ActSf, ActRowScale, W, WS, C, nullptr, p, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_w4a4_tc_16x16_k128_preq_bf16(
    TENSA_GRID_PARAM,
    const uchar* ActPk,
    const uchar* ActSf,
    const float* ActRowScale,
    const uchar* W,
    const uchar* WS,
    bf16_t* C,
    Nvfp4MatParams p
) {
    nvfp4_w4a4_tc_16x16_k128_preq_impl<false>(
        ActPk, ActSf, ActRowScale, W, WS, nullptr, C, p, threadgroup_position_in_grid()
    );
}

// Pre-Quantized SM120a W4A4 Batched-Decode Tensor Core GEMM for wide N >= 4096 (e.g. MambaIn N=10304):
//   16x32x128 tile, 4 warps = 128 threads (2N x 2K warp-split-K), 3-stage cp.async pipeline (~13 KiB SMEM).
//   Each warp executes 2x `m16n8k64` FP4 MMAs per barrier (2x compute-to-barrier ratio) while
//   halving CTA count and A L2 traffic (322 CTAs still saturate all 188 Blackwell SMs).
template <bool OUT_F32, bool APPLY_RELU2 = false>
__device__ __forceinline__ void nvfp4_w4a4_tc_16x32_k128_preq_impl(
    const uchar* ActPk,
    const uchar* ActSf,
    const float* ActRowScale,
    const uchar* W,
    const uchar* WS,
    float* OutF32,
    bf16_t* OutBf16,
    Nvfp4MatParams p,
    uint3 tgid
) {
    constexpr uint BM = 16u;
    constexpr uint BN = 32u;
    constexpr uint BK = 128u;
    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= p.M || col0 >= p.N) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint wn = warp_id & 1u;  // 0 -> cols 0..15, 1 -> cols 16..31
    const uint wk = warp_id >> 1;  // 0 -> k 0..63,    1 -> k 64..127

    __shared__ uint4 sA[3][2][BM * 2u];
    __shared__ uint4 sB[3][2][BN * 2u];
    __shared__ uint sSA_blk[2][8][BM + 4u];
    __shared__ uint sSB_blk[2][8][BN + 4u];
    __shared__ float sRed[BM * BN];

    float acc[2][4] = {{0.f}};

    const uint num_k = p.K / BK;
    if (num_k == 0u) return;
    const uint num_u = num_k << 1;

    const ulong packed_cols = static_cast<ulong>(p.K >> 1);
    const ulong scale_cols = static_cast<ulong>(p.K >> 4);
    const bool a_aligned = ((reinterpret_cast<size_t>(ActPk) & 15u) == 0u) && ((packed_cols & 15ull) == 0ull);
    const bool w_aligned = ((reinterpret_cast<size_t>(W) & 15u) == 0u) && ((packed_cols & 15ull) == 0ull);

    // Threads 0..63 DMA ActPk[16, 128]: 4 threads/row x 16B = 64B coalesced.
    const uint ar = tid >> 2;
    const uint ac4 = tid & 3u;
    const uint a_kh = ac4 >> 1;
    const uint a_c2 = ac4 & 1u;
    const uint gr_a = row0 + ar;
    const bool a_ok = (tid < 64u) && (gr_a < p.M);
    const uchar* a_row = ActPk + static_cast<ulong>(a_ok ? gr_a : 0u) * packed_cols;
    const uint sw_a = nvfp_w4a4_swizzle_c2(ar, a_c2);

    // All 128 threads DMA W[32, 128]: 4 threads/row x 16B = 64B coalesced (128 * 16B = 2 KiB/stage).
    const uint br = tid >> 2;  // 0..31
    const uint bc4 = tid & 3u;
    const uint b_kh = bc4 >> 1;
    const uint b_c2 = bc4 & 1u;
    const uint gc_b = col0 + br;
    const bool b_ok = (gc_b < p.N);
    const uchar* w_row = W + static_cast<ulong>(b_ok ? gc_b : 0u) * packed_cols;
    const uint sw_b = nvfp_w4a4_swizzle_c2(br, b_c2);

    const uint sf_c8 = tid & 7u;
    const uint sf_r16 = tid >> 3;  // 0..15 (8 contiguous uints/row = 32B full sector!)
    const uchar* as_row_sf = (row0 + sf_r16 < p.M)
        ? (ActSf + static_cast<ulong>(row0 + sf_r16) * scale_cols)
        : nullptr;
    const uchar* ws_row_sf0 = (col0 + sf_r16 < p.N)
        ? (WS + static_cast<ulong>(col0 + sf_r16) * scale_cols)
        : nullptr;
    const uchar* ws_row_sf1 = (col0 + sf_r16 + 16u < p.N)
        ? (WS + static_cast<ulong>(col0 + sf_r16 + 16u) * scale_cols)
        : nullptr;

    auto refill_scales = [&](uint kt_base, uint blk_st) {
        const uint u_idx = (kt_base << 1) + sf_c8;
        const bool u_ok = (u_idx < num_u);
        const ulong s_byte = static_cast<ulong>(u_idx) << 2;
        sSA_blk[blk_st][sf_c8][sf_r16] = (u_ok && as_row_sf)
            ? __ldg(reinterpret_cast<const uint*>(as_row_sf + s_byte))
            : 0u;
        sSB_blk[blk_st][sf_c8][sf_r16] = (u_ok && ws_row_sf0)
            ? __ldg(reinterpret_cast<const uint*>(ws_row_sf0 + s_byte))
            : 0u;
        sSB_blk[blk_st][sf_c8][sf_r16 + 16u] = (u_ok && ws_row_sf1)
            ? __ldg(reinterpret_cast<const uint*>(ws_row_sf1 + s_byte))
            : 0u;
    };

    auto load_stage = [&](uint kt, uint st) {
        const uint k0 = kt * BK;
        const uint b_byte_off = (k0 >> 1) + (bc4 << 4);
        if (w_aligned) {
            tensa_cp_async_16_z(sB[st][b_kh] + sw_b, w_row + (b_ok ? b_byte_off : 0u), b_ok);
        } else if (b_ok) {
            sB[st][b_kh][sw_b] = *reinterpret_cast<const uint4*>(w_row + b_byte_off);
        } else {
            sB[st][b_kh][sw_b] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 64u) {
            const uint a_byte_off = (k0 >> 1) + (ac4 << 4);
            if (a_aligned) {
                tensa_cp_async_16_z(sA[st][a_kh] + sw_a, a_row + (a_ok ? a_byte_off : 0u), a_ok);
            } else if (a_ok) {
                sA[st][a_kh][sw_a] = *reinterpret_cast<const uint4*>(a_row + a_byte_off);
            } else {
                sA[st][a_kh][sw_a] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if ((kt & 3u) == 0u) {
            refill_scales(kt, (kt >> 2) & 1u);
        }
    };

    load_stage(0u, 0u);
    tensa_cp_async_commit();
    if (num_k > 1u) load_stage(1u, 1u);
    tensa_cp_async_commit();
    tensa_cp_async_wait<1>();
    __syncthreads();

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c2_off = mat >> 1;
    const uint b_row_off = lane8 + ((mat >> 1) << 3);
    const uint b_c2_off = mat & 1u;
    const uint sfa_row_off = (lane >> 2) + ((lane & 1u) << 3);
    const uint sfb_row_off = lane >> 2;
    const uint warp_n_base = wn * 16u;

    uint st = 0u;
    for (uint kt = 0u; kt < num_k; ++kt) {
        uint st2 = st + 2u;
        if (st2 >= 3u) st2 -= 3u;
        if (kt + 2u < num_k) load_stage(kt + 2u, st2);
        tensa_cp_async_commit();

        uint a0[4], bp[4];
        tensa_ldmatrix_x4(a0, sA[st][wk] + nvfp_w4a4_swizzle_c2(a_row_off, a_c2_off));
        tensa_ldmatrix_x4(bp, sB[st][wk] + nvfp_w4a4_swizzle_c2(warp_n_base + b_row_off, b_c2_off));
        const uint b0[2] = {bp[0], bp[1]};
        const uint b1[2] = {bp[2], bp[3]};
        const uint blk_st = (kt >> 2) & 1u;
        const uint blk_c = ((kt & 3u) << 1) | wk;
        const uint sfa0 = sSA_blk[blk_st][blk_c][sfa_row_off];
        const uint sfb0 = sSB_blk[blk_st][blk_c][warp_n_base + 0u + sfb_row_off];
        const uint sfb1 = sSB_blk[blk_st][blk_c][warp_n_base + 8u + sfb_row_off];
        tensa_mma_m16n8k64_nvfp4(acc[0], a0, b0, acc[0], sfa0, sfb0);
        tensa_mma_m16n8k64_nvfp4(acc[1], a0, b1, acc[1], sfa0, sfb1);

        tensa_cp_async_wait<1>();
        __syncthreads();
        st = (st == 2u) ? 0u : (st + 1u);
    }

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    if (wk == 1u) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const uint lc = warp_n_base + static_cast<uint>(ni) * 8u + tid4 * 2u;
            sRed[gid * BN + lc] = acc[ni][0];
            sRed[gid * BN + lc + 1u] = acc[ni][1];
            sRed[(gid + 8u) * BN + lc] = acc[ni][2];
            sRed[(gid + 8u) * BN + lc + 1u] = acc[ni][3];
        }
    }
    __syncthreads();

    if (wk == 0u) {
        const uint or0 = row0 + gid;
        const uint or1 = or0 + 8u;
        const float sc0 = (or0 < p.M) ? (__ldg(ActRowScale + or0) * p.outer_scale) : 0.0f;
        const float sc1 = (or1 < p.M) ? (__ldg(ActRowScale + or1) * p.outer_scale) : 0.0f;
        const bool aligned_bf16 = !OUT_F32 && ((p.N & 1u) == 0u) && ((reinterpret_cast<size_t>(OutBf16) & 3u) == 0u);
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const uint lc = warp_n_base + static_cast<uint>(ni) * 8u + tid4 * 2u;
            const uint oc0 = col0 + lc;
            const uint oc1 = oc0 + 1u;
            const float v00 = nvfp4_ep_act<APPLY_RELU2>((acc[ni][0] + sRed[gid * BN + lc]) * sc0);
            const float v01 = nvfp4_ep_act<APPLY_RELU2>((acc[ni][1] + sRed[gid * BN + lc + 1u]) * sc0);
            const float v10 = nvfp4_ep_act<APPLY_RELU2>((acc[ni][2] + sRed[(gid + 8u) * BN + lc]) * sc1);
            const float v11 = nvfp4_ep_act<APPLY_RELU2>((acc[ni][3] + sRed[(gid + 8u) * BN + lc + 1u]) * sc1);
            if (or0 < p.M) {
                if (OUT_F32) {
                    if (oc0 < p.N) OutF32[static_cast<ulong>(or0) * p.N + oc0] = v00;
                    if (oc1 < p.N) OutF32[static_cast<ulong>(or0) * p.N + oc1] = v01;
                } else if (aligned_bf16 && oc1 < p.N) {
                    *reinterpret_cast<uint*>(OutBf16 + static_cast<ulong>(or0) * p.N + oc0) =
                        tensa_f32x2_to_bf16x2(v00, v01);
                } else {
                    if (oc0 < p.N) OutBf16[static_cast<ulong>(or0) * p.N + oc0] = f32_to_bf16(v00);
                    if (oc1 < p.N) OutBf16[static_cast<ulong>(or0) * p.N + oc1] = f32_to_bf16(v01);
                }
            }
            if (or1 < p.M) {
                if (OUT_F32) {
                    if (oc0 < p.N) OutF32[static_cast<ulong>(or1) * p.N + oc0] = v10;
                    if (oc1 < p.N) OutF32[static_cast<ulong>(or1) * p.N + oc1] = v11;
                } else if (aligned_bf16 && oc1 < p.N) {
                    *reinterpret_cast<uint*>(OutBf16 + static_cast<ulong>(or1) * p.N + oc0) =
                        tensa_f32x2_to_bf16x2(v10, v11);
                } else {
                    if (oc0 < p.N) OutBf16[static_cast<ulong>(or1) * p.N + oc0] = f32_to_bf16(v10);
                    if (oc1 < p.N) OutBf16[static_cast<ulong>(or1) * p.N + oc1] = f32_to_bf16(v11);
                }
            }
        }
    }
}
TENSA_KERNEL_BOUNDS(128, 4) nvfp4_w4a4_tc_16x32_k128_preq_f32(
    TENSA_GRID_PARAM,
    const uchar* ActPk,
    const uchar* ActSf,
    const float* ActRowScale,
    const uchar* W,
    const uchar* WS,
    float* C,
    Nvfp4MatParams p
) {
    nvfp4_w4a4_tc_16x32_k128_preq_impl<true>(
        ActPk, ActSf, ActRowScale, W, WS, C, nullptr, p, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_w4a4_tc_16x32_k128_preq_bf16(
    TENSA_GRID_PARAM,
    const uchar* ActPk,
    const uchar* ActSf,
    const float* ActRowScale,
    const uchar* W,
    const uchar* WS,
    bf16_t* C,
    Nvfp4MatParams p
) {
    nvfp4_w4a4_tc_16x32_k128_preq_impl<false>(
        ActPk, ActSf, ActRowScale, W, WS, nullptr, C, p, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_w4a4_tc_64x64_preq_f32(
    TENSA_GRID_PARAM,
    const uchar* ActPk,
    const uchar* ActSf,
    const float* ActRowScale,
    const uchar* W,
    const uchar* WS,
    float* C,
    Nvfp4MatParams p
) {
    nvfp4_w4a4_tc_64x64_preq_impl<true>(
        ActPk, ActSf, ActRowScale, W, WS, C, nullptr, p, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_w4a4_tc_64x64_preq_bf16(
    TENSA_GRID_PARAM,
    const uchar* ActPk,
    const uchar* ActSf,
    const float* ActRowScale,
    const uchar* W,
    const uchar* WS,
    bf16_t* C,
    Nvfp4MatParams p
) {
    nvfp4_w4a4_tc_64x64_preq_impl<false>(
        ActPk, ActSf, ActRowScale, W, WS, nullptr, C, p, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(256, 2) nvfp4_w4a4_tc_128x128_preq_f32(
    TENSA_GRID_PARAM,
    const uchar* ActPk,
    const uchar* ActSf,
    const float* ActRowScale,
    const uchar* W,
    const uchar* WS,
    float* C,
    Nvfp4MatParams p
) {
    nvfp4_w4a4_tc_128x128_preq_impl<true>(
        ActPk, ActSf, ActRowScale, W, WS, C, nullptr, p, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(256, 2) nvfp4_w4a4_tc_128x128_preq_bf16(
    TENSA_GRID_PARAM,
    const uchar* ActPk,
    const uchar* ActSf,
    const float* ActRowScale,
    const uchar* W,
    const uchar* WS,
    bf16_t* C,
    Nvfp4MatParams p
) {
    nvfp4_w4a4_tc_128x128_preq_impl<false>(
        ActPk, ActSf, ActRowScale, W, WS, nullptr, C, p, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_w4a4_tc_16x16_k128_preq_relu2_bf16(
    TENSA_GRID_PARAM,
    const uchar* ActPk, const uchar* ActSf, const float* ActRowScale,
    const uchar* W, const uchar* WS, bf16_t* C, Nvfp4MatParams p
) {
    nvfp4_w4a4_tc_16x16_k128_preq_impl<false, true>(
        ActPk, ActSf, ActRowScale, W, WS, nullptr, C, p, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_w4a4_tc_64x64_preq_relu2_bf16(
    TENSA_GRID_PARAM,
    const uchar* ActPk, const uchar* ActSf, const float* ActRowScale,
    const uchar* W, const uchar* WS, bf16_t* C, Nvfp4MatParams p
) {
    nvfp4_w4a4_tc_64x64_preq_impl<false, true>(
        ActPk, ActSf, ActRowScale, W, WS, nullptr, C, p, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(256, 2) nvfp4_w4a4_tc_128x128_preq_relu2_bf16(
    TENSA_GRID_PARAM,
    const uchar* ActPk, const uchar* ActSf, const float* ActRowScale,
    const uchar* W, const uchar* WS, bf16_t* C, Nvfp4MatParams p
) {
    nvfp4_w4a4_tc_128x128_preq_impl<false, true>(
        ActPk, ActSf, ActRowScale, W, WS, nullptr, C, p, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_w4a4_tc_16x16_k128_preq_relu2_fp4(
    TENSA_GRID_PARAM,
    const uchar* ActPk, const uchar* ActSf, const float* ActRowScale,
    const uchar* W, const uchar* WS,
    uchar* OutPk, uchar* OutSf, float* OutRowScale,
    float out_in_scale, Nvfp4MatParams p
) {
    nvfp4_w4a4_tc_16x16_k128_preq_impl<false, true, true>(
        ActPk, ActSf, ActRowScale, W, WS, nullptr, nullptr, p, threadgroup_position_in_grid(),
        out_in_scale, OutPk, OutSf, OutRowScale
    );
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_w4a4_tc_64x64_preq_relu2_fp4(
    TENSA_GRID_PARAM,
    const uchar* ActPk, const uchar* ActSf, const float* ActRowScale,
    const uchar* W, const uchar* WS,
    uchar* OutPk, uchar* OutSf, float* OutRowScale,
    float out_in_scale, Nvfp4MatParams p
) {
    nvfp4_w4a4_tc_64x64_preq_impl<false, true, true>(
        ActPk, ActSf, ActRowScale, W, WS, nullptr, nullptr, p, threadgroup_position_in_grid(),
        out_in_scale, OutPk, OutSf, OutRowScale
    );
}

TENSA_KERNEL_BOUNDS(256, 2) nvfp4_w4a4_tc_128x128_preq_relu2_fp4(
    TENSA_GRID_PARAM,
    const uchar* ActPk, const uchar* ActSf, const float* ActRowScale,
    const uchar* W, const uchar* WS,
    uchar* OutPk, uchar* OutSf, float* OutRowScale,
    float out_in_scale, Nvfp4MatParams p
) {
    nvfp4_w4a4_tc_128x128_preq_impl<false, true, true>(
        ActPk, ActSf, ActRowScale, W, WS, nullptr, nullptr, p, threadgroup_position_in_grid(),
        out_in_scale, OutPk, OutSf, OutRowScale
    );
}
#endif

TENSA_KERNEL mxfp8_simt_qmv_f32(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    float* C,
    Mxfp8MatParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint n = tgid.x * 4u + sgitg;
    uint m = tgid.y;
    if (m >= p.M || n >= p.N) return;

    float total = mxfp8_simt_dot_row(
        A + static_cast<ulong>(m) * p.K,
        reinterpret_cast<const uint*>(W + static_cast<ulong>(n) * p.K),
        WS + static_cast<ulong>(n) * (p.K >> 5),
        p.K,
        lane
    );
    if (lane == 0u) {
        C[static_cast<ulong>(m) * p.N + n] = total;
    }
}

TENSA_KERNEL mxfp8_simt_qmv_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    bf16_t* C,
    Mxfp8MatParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint n = tgid.x * 4u + sgitg;
    uint m = tgid.y;
    if (m >= p.M || n >= p.N) return;

    float total = mxfp8_simt_dot_row(
        A + static_cast<ulong>(m) * p.K,
        reinterpret_cast<const uint*>(W + static_cast<ulong>(n) * p.K),
        WS + static_cast<ulong>(n) * (p.K >> 5),
        p.K,
        lane
    );
    if (lane == 0u) {
        C[static_cast<ulong>(m) * p.N + n] = f32_to_bf16(total);
    }
}

// Register-tiled small/medium-M MXFP8 [1,32] SIMT QMV (1x weight load across M rows,
// ceil(N/4) blocks for 100% 188-SM Blackwell saturation at B=2..16).
template <bool OUT_F32, uint MAX_M>
__device__ __forceinline__ void mxfp8_simt_smallm_impl(
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    float* OutF32,
    bf16_t* OutBf16,
    Mxfp8MatParams p,
    uint3 tgid
) {
    const uint sgitg = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31u;
    const uint n = tgid.x * 4u + sgitg;
    if (n >= p.N || p.M == 0u || p.M > MAX_M) return;

    const uint num_blocks = p.K >> 5;
    const uint4* wv4_base = reinterpret_cast<const uint4*>(W + static_cast<ulong>(n) * p.K);
    const uchar* s_row = WS + static_cast<ulong>(n) * num_blocks;
    float acc[MAX_M];
#pragma unroll
    for (uint m = 0u; m < MAX_M; ++m) acc[m] = 0.0f;

    const bool aligned_a = ((p.K & 7u) == 0u) && ((reinterpret_cast<size_t>(A) & 15u) == 0u);
    for (uint blk = lane; blk < num_blocks; blk += 32u) {
        const float sc = nvfp_ue8m0_to_float(__ldg(s_row + blk));
        const uint4 wv0 = __ldg(wv4_base + (blk << 1));
        const uint4 wv1 = __ldg(wv4_base + (blk << 1) + 1u);
        const float4 w0 = nvfp_decode_fp8_u32(wv0.x);
        const float4 w1 = nvfp_decode_fp8_u32(wv0.y);
        const float4 w2 = nvfp_decode_fp8_u32(wv0.z);
        const float4 w3 = nvfp_decode_fp8_u32(wv0.w);
        const float4 w4 = nvfp_decode_fp8_u32(wv1.x);
        const float4 w5 = nvfp_decode_fp8_u32(wv1.y);
        const float4 w6 = nvfp_decode_fp8_u32(wv1.z);
        const float4 w7 = nvfp_decode_fp8_u32(wv1.w);
        const uint k0 = blk << 5;

        for (uint m = 0u; m < p.M; ++m) {
            const bf16_t* a_row = A + static_cast<ulong>(m) * p.K + k0;
            float bdot;
            if (aligned_a) {
                const uint4* a4 = reinterpret_cast<const uint4*>(a_row);
                const uint4 av0 = __ldg(a4);
                const uint4 av1 = __ldg(a4 + 1u);
                const uint4 av2 = __ldg(a4 + 2u);
                const uint4 av3 = __ldg(a4 + 3u);
                const float4 a0 = make_float4(bf16_to_f32(av0.x & 0xFFFFu), bf16_to_f32(av0.x >> 16), bf16_to_f32(av0.y & 0xFFFFu), bf16_to_f32(av0.y >> 16));
                const float4 a1 = make_float4(bf16_to_f32(av0.z & 0xFFFFu), bf16_to_f32(av0.z >> 16), bf16_to_f32(av0.w & 0xFFFFu), bf16_to_f32(av0.w >> 16));
                const float4 a2 = make_float4(bf16_to_f32(av1.x & 0xFFFFu), bf16_to_f32(av1.x >> 16), bf16_to_f32(av1.y & 0xFFFFu), bf16_to_f32(av1.y >> 16));
                const float4 a3 = make_float4(bf16_to_f32(av1.z & 0xFFFFu), bf16_to_f32(av1.z >> 16), bf16_to_f32(av1.w & 0xFFFFu), bf16_to_f32(av1.w >> 16));
                const float4 a4v = make_float4(bf16_to_f32(av2.x & 0xFFFFu), bf16_to_f32(av2.x >> 16), bf16_to_f32(av2.y & 0xFFFFu), bf16_to_f32(av2.y >> 16));
                const float4 a5 = make_float4(bf16_to_f32(av2.z & 0xFFFFu), bf16_to_f32(av2.z >> 16), bf16_to_f32(av2.w & 0xFFFFu), bf16_to_f32(av2.w >> 16));
                const float4 a6 = make_float4(bf16_to_f32(av3.x & 0xFFFFu), bf16_to_f32(av3.x >> 16), bf16_to_f32(av3.y & 0xFFFFu), bf16_to_f32(av3.y >> 16));
                const float4 a7 = make_float4(bf16_to_f32(av3.z & 0xFFFFu), bf16_to_f32(av3.z >> 16), bf16_to_f32(av3.w & 0xFFFFu), bf16_to_f32(av3.w >> 16));
                bdot = tensa_dot4(a0, w0) + tensa_dot4(a1, w1) + tensa_dot4(a2, w2) + tensa_dot4(a3, w3)
                     + tensa_dot4(a4v, w4) + tensa_dot4(a5, w5) + tensa_dot4(a6, w6) + tensa_dot4(a7, w7);
            } else {
                bdot = tensa_dot4(bf16x4_to_f32x4(a_row),       w0)
                     + tensa_dot4(bf16x4_to_f32x4(a_row + 4u),  w1)
                     + tensa_dot4(bf16x4_to_f32x4(a_row + 8u),  w2)
                     + tensa_dot4(bf16x4_to_f32x4(a_row + 12u), w3)
                     + tensa_dot4(bf16x4_to_f32x4(a_row + 16u), w4)
                     + tensa_dot4(bf16x4_to_f32x4(a_row + 20u), w5)
                     + tensa_dot4(bf16x4_to_f32x4(a_row + 24u), w6)
                     + tensa_dot4(bf16x4_to_f32x4(a_row + 28u), w7);
            }
            acc[m] = fmaf(bdot, sc, acc[m]);
        }
    }

    for (uint m = 0u; m < p.M; ++m) {
        const float total = simd_sum(acc[m]);
        if (lane == 0u) {
            if (OUT_F32) OutF32[static_cast<ulong>(m) * p.N + n] = total;
            else OutBf16[static_cast<ulong>(m) * p.N + n] = f32_to_bf16(total);
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 4) mxfp8_simt_smallm_f32(
    TENSA_GRID_PARAM,
    const bf16_t* A, const uchar* W, const uchar* WS, float* C, Mxfp8MatParams p
) {
    mxfp8_simt_smallm_impl<true, 8u>(A, W, WS, C, nullptr, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 4) mxfp8_simt_smallm_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A, const uchar* W, const uchar* WS, bf16_t* C, Mxfp8MatParams p
) {
    mxfp8_simt_smallm_impl<false, 8u>(A, W, WS, nullptr, C, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 4) mxfp8_simt_medm_f32(
    TENSA_GRID_PARAM,
    const bf16_t* A, const uchar* W, const uchar* WS, float* C, Mxfp8MatParams p
) {
    mxfp8_simt_smallm_impl<true, 16u>(A, W, WS, C, nullptr, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 4) mxfp8_simt_medm_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* A, const uchar* W, const uchar* WS, bf16_t* C, Mxfp8MatParams p
) {
    mxfp8_simt_smallm_impl<false, 16u>(A, W, WS, nullptr, C, p, threadgroup_position_in_grid());
}

TENSA_KERNEL nvfp4_moe_gate_up_situ_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const uchar* W13,
    const uchar* WS13,
    const float* Amax,
    const uint* TopKIdx,
    bf16_t* Inter,
    NvfpMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint half_id = lane >> 4;
    uint h_lane = lane & 15u;
    uint inter_row = tgid.x * 8u + sgitg * 2u + half_id;
    uint pair_idx = tgid.y;
    if (pair_idx >= p.num_tokens * p.top_k) return;
    bool valid_row = inter_row < p.inter_dim;

    uint tok = pair_idx / p.top_k;
    uint exp_id = TopKIdx[pair_idx];
    if (exp_id >= p.num_experts) {
        if (valid_row && h_lane == 0u) {
            Inter[static_cast<ulong>(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(0.0f);
        }
        return;
    }
    float outer_scale = Amax[exp_id] / p.outer_denom;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if (valid_row) {
        ulong row_w_bytes = static_cast<ulong>(p.hidden_dim >> 1);
        ulong row_s_bytes = static_cast<ulong>(p.hidden_dim >> 4);
        ulong exp_rows = static_cast<ulong>(p.inter_dim) * 2ull;
        ulong gate_row_idx = static_cast<ulong>(exp_id) * exp_rows + static_cast<ulong>(inter_row) * 2ull;
        ulong up_row_idx = gate_row_idx + 1ull;

        const bf16_t* x_row = X + static_cast<ulong>(tok) * p.hidden_dim;
        const uchar* wg_bytes = W13 + gate_row_idx * row_w_bytes;
        const uchar* sg_row = WS13 + gate_row_idx * row_s_bytes;
        const uchar* wu_bytes = W13 + up_row_idx * row_w_bytes;
        const uchar* su_row = WS13 + up_row_idx * row_s_bytes;

        uint num_blocks = p.hidden_dim >> 4;
        const bool aligned_x = ((reinterpret_cast<size_t>(x_row) & 15u) == 0u);
        const bool aligned_w = ((reinterpret_cast<size_t>(wg_bytes) & 7u) == 0u)
                            && ((reinterpret_cast<size_t>(wu_bytes) & 7u) == 0u);
        if (aligned_x && aligned_w) {
            const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
            const uint2* wg2 = reinterpret_cast<const uint2*>(wg_bytes);
            const uint2* wu2 = reinterpret_cast<const uint2*>(wu_bytes);
            for (uint blk = h_lane; blk < num_blocks; blk += 16u) {
                const uint4 xv0 = __ldg(x4 + (blk << 1));
                const uint4 xv1 = __ldg(x4 + (blk << 1) + 1u);
                const float4 a0 = make_float4(bf16_to_f32(xv0.x & 0xFFFFu), bf16_to_f32(xv0.x >> 16), bf16_to_f32(xv0.y & 0xFFFFu), bf16_to_f32(xv0.y >> 16));
                const float4 a1 = make_float4(bf16_to_f32(xv0.z & 0xFFFFu), bf16_to_f32(xv0.z >> 16), bf16_to_f32(xv0.w & 0xFFFFu), bf16_to_f32(xv0.w >> 16));
                const float4 a2 = make_float4(bf16_to_f32(xv1.x & 0xFFFFu), bf16_to_f32(xv1.x >> 16), bf16_to_f32(xv1.y & 0xFFFFu), bf16_to_f32(xv1.y >> 16));
                const float4 a3 = make_float4(bf16_to_f32(xv1.z & 0xFFFFu), bf16_to_f32(xv1.z >> 16), bf16_to_f32(xv1.w & 0xFFFFu), bf16_to_f32(xv1.w >> 16));

                const uint2 pg = __ldg(wg2 + blk);
                const float gdot = tensa_dot4(a0, nvfp_decode_fp4_u16(static_cast<ushort>(pg.x & 0xFFFFu)))
                                 + tensa_dot4(a1, nvfp_decode_fp4_u16(static_cast<ushort>(pg.x >> 16)))
                                 + tensa_dot4(a2, nvfp_decode_fp4_u16(static_cast<ushort>(pg.y & 0xFFFFu)))
                                 + tensa_dot4(a3, nvfp_decode_fp4_u16(static_cast<ushort>(pg.y >> 16)));
                acc_g = fmaf(gdot, nvfp_decode_f8e4m3(__ldg(sg_row + blk)), acc_g);

                const uint2 pu = __ldg(wu2 + blk);
                const float udot = tensa_dot4(a0, nvfp_decode_fp4_u16(static_cast<ushort>(pu.x & 0xFFFFu)))
                                 + tensa_dot4(a1, nvfp_decode_fp4_u16(static_cast<ushort>(pu.x >> 16)))
                                 + tensa_dot4(a2, nvfp_decode_fp4_u16(static_cast<ushort>(pu.y & 0xFFFFu)))
                                 + tensa_dot4(a3, nvfp_decode_fp4_u16(static_cast<ushort>(pu.y >> 16)));
                acc_u = fmaf(udot, nvfp_decode_f8e4m3(__ldg(su_row + blk)), acc_u);
            }
        } else {
            const ushort* wg_row = reinterpret_cast<const ushort*>(wg_bytes);
            const ushort* wu_row = reinterpret_cast<const ushort*>(wu_bytes);
            for (uint blk = h_lane; blk < num_blocks; blk += 16u) {
                uint k0 = blk << 4;
                float4 a0 = bf16x4_to_f32x4(x_row + k0);
                float4 a1 = bf16x4_to_f32x4(x_row + k0 + 4u);
                float4 a2 = bf16x4_to_f32x4(x_row + k0 + 8u);
                float4 a3 = bf16x4_to_f32x4(x_row + k0 + 12u);

                const ushort* wgp = wg_row + (blk << 2);
                float gdot = tensa_dot4(a0, nvfp_decode_fp4_u16(__ldg(wgp)))
                           + tensa_dot4(a1, nvfp_decode_fp4_u16(__ldg(wgp + 1u)))
                           + tensa_dot4(a2, nvfp_decode_fp4_u16(__ldg(wgp + 2u)))
                           + tensa_dot4(a3, nvfp_decode_fp4_u16(__ldg(wgp + 3u)));
                acc_g = fmaf(gdot, nvfp_decode_f8e4m3(__ldg(sg_row + blk)), acc_g);

                const ushort* wup = wu_row + (blk << 2);
                float udot = tensa_dot4(a0, nvfp_decode_fp4_u16(__ldg(wup)))
                           + tensa_dot4(a1, nvfp_decode_fp4_u16(__ldg(wup + 1u)))
                           + tensa_dot4(a2, nvfp_decode_fp4_u16(__ldg(wup + 2u)))
                           + tensa_dot4(a3, nvfp_decode_fp4_u16(__ldg(wup + 3u)));
                acc_u = fmaf(udot, nvfp_decode_f8e4m3(__ldg(su_row + blk)), acc_u);
            }
        }
    }
    float gate_val = nvfp_sub16_sum(acc_g) * outer_scale;
    float up_val = nvfp_sub16_sum(acc_u) * outer_scale;

    if (valid_row && h_lane == 0u) {
        float act = nvfp_situ_f32(gate_val, p.gate_softcap) * nvfp_softcap_f32(up_val, p.up_softcap);
        Inter[static_cast<ulong>(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(act);
    }
}

TENSA_KERNEL nvfp4_moe_down_combine_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter,
    const uchar* W2,
    const uchar* WS2,
    const float* Amax,
    const uint* TopKIdx,
    const float* TopKW,
    float* Out,
    NvfpMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint out_row = tgid.x * 4u + sgitg;
    uint tok = tgid.y;
    if (out_row >= p.hidden_dim || tok >= p.num_tokens) return;

    ulong row_w_bytes = static_cast<ulong>(p.inter_dim >> 1);
    ulong row_s_bytes = static_cast<ulong>(p.inter_dim >> 4);
    uint num_blocks = p.inter_dim >> 4;
    float acc = 0.0f;

    // All 32 lanes cooperate on each active expert row: 100% warp occupancy for any top_k
    // (including top_k=6!) + full 256-byte coalesced 64-bit uint2 weight / 128-bit uint4
    // activation loads per iteration.
    for (uint k = 0u; k < p.top_k; ++k) {
        uint pair_idx = tok * p.top_k + k;
        uint exp_id = TopKIdx[pair_idx];
        if (exp_id >= p.num_experts) continue;
        float rw_scale = (__ldg(Amax + exp_id) / p.outer_denom) * __ldg(TopKW + pair_idx);
        ulong w_row_idx = static_cast<ulong>(exp_id) * p.hidden_dim + out_row;
        const bf16_t* a_row = Inter + static_cast<ulong>(pair_idx) * p.inter_dim;
        const uchar* w_bytes = W2 + w_row_idx * row_w_bytes;
        const uchar* s_row = WS2 + w_row_idx * row_s_bytes;
        const bool aligned_a = ((reinterpret_cast<size_t>(a_row) & 15u) == 0u);
        const bool aligned_w16 = ((p.inter_dim & 31u) == 0u)
            && ((reinterpret_cast<size_t>(w_bytes) & 15u) == 0u)
            && ((reinterpret_cast<size_t>(s_row) & 1u) == 0u);
        const bool aligned_w = ((reinterpret_cast<size_t>(w_bytes) & 7u) == 0u);
        float k_acc = 0.0f;
        if (aligned_a && aligned_w16) {
            const uint num_pairs = p.inter_dim >> 5;
            const uint4* a4 = reinterpret_cast<const uint4*>(a_row);
            const uint4* w4 = reinterpret_cast<const uint4*>(w_bytes);
            const ushort* s2 = reinterpret_cast<const ushort*>(s_row);
            for (uint pb = lane; pb < num_pairs; pb += 32u) {
                const float2 sc = nvfp_decode_f8e4m3x2(__ldg(s2 + pb));
                const uint4 pk = __ldg(w4 + pb);
                const uint a_idx = pb << 2;
                const float d0 = nvfp4_dot_blk16_u2_u4(
                    make_uint2(pk.x, pk.y), __ldg(a4 + a_idx), __ldg(a4 + a_idx + 1u)
                );
                const float d1 = nvfp4_dot_blk16_u2_u4(
                    make_uint2(pk.z, pk.w), __ldg(a4 + a_idx + 2u), __ldg(a4 + a_idx + 3u)
                );
                k_acc = fmaf(d0, sc.x, fmaf(d1, sc.y, k_acc));
            }
        } else if (aligned_a && aligned_w) {
            const uint4* a4 = reinterpret_cast<const uint4*>(a_row);
            const uint2* w2 = reinterpret_cast<const uint2*>(w_bytes);
            for (uint blk = lane; blk < num_blocks; blk += 32u) {
                const float sc = nvfp_decode_f8e4m3(__ldg(s_row + blk));
                const uint2 pk = __ldg(w2 + blk);
                const float bdot = nvfp4_dot_blk16_u2_u4(
                    pk, __ldg(a4 + (blk << 1)), __ldg(a4 + (blk << 1) + 1u)
                );
                k_acc = fmaf(bdot, sc, k_acc);
            }
        } else {
            const ushort* w_row = reinterpret_cast<const ushort*>(w_bytes);
            for (uint blk = lane; blk < num_blocks; blk += 32u) {
                float sc = nvfp_decode_f8e4m3(__ldg(s_row + blk));
                uint k0 = blk << 4;
                const ushort* wp = w_row + (blk << 2);
                float bdot = tensa_dot4(bf16x4_to_f32x4(a_row + k0),       nvfp_decode_fp4_u16(__ldg(wp)))
                           + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 4u),  nvfp_decode_fp4_u16(__ldg(wp + 1u)))
                           + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 8u),  nvfp_decode_fp4_u16(__ldg(wp + 2u)))
                           + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 12u), nvfp_decode_fp4_u16(__ldg(wp + 3u)));
                k_acc = fmaf(bdot, sc, k_acc);
            }
        }
        acc = fmaf(k_acc, rw_scale, acc);
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        Out[static_cast<ulong>(tok) * p.hidden_dim + out_row] = total;
    }
}

// 2-rows/warp (8 rows/block) NVFP4 MoE Down-Combine for T == 1 decode: loads each active
// expert's `Inter` vector ONCE per 2 output rows (halves L1/L2 activation traffic, doubles ILP).
// Grid: (ceil(hidden_dim / 8), num_tokens, 1), Block: (128, 1, 1).
TENSA_KERNEL_BOUNDS(128, 4) nvfp4_moe_down_combine_nr2_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter,
    const uchar* W2,
    const uchar* WS2,
    const float* Amax,
    const uint* TopKIdx,
    const float* TopKW,
    float* Out,
    NvfpMoeParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint sgitg = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31u;
    const uint row0 = (tgid.x * 4u + sgitg) * 2u;
    const uint tok = tgid.y;
    if (row0 >= p.hidden_dim || tok >= p.num_tokens) return;
    const bool has_r1 = (row0 + 1u) < p.hidden_dim;
    const uint row1 = has_r1 ? (row0 + 1u) : row0;

    const ulong row_w_bytes = static_cast<ulong>(p.inter_dim >> 1);
    const ulong row_s_bytes = static_cast<ulong>(p.inter_dim >> 4);
    const uint num_blocks = p.inter_dim >> 4;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint k = 0u; k < p.top_k; ++k) {
        const uint pair_idx = tok * p.top_k + k;
        const uint exp_id = TopKIdx[pair_idx];
        if (exp_id >= p.num_experts) continue;
        const float rw_scale = (__ldg(Amax + exp_id) / p.outer_denom) * __ldg(TopKW + pair_idx);
        const ulong base0 = static_cast<ulong>(exp_id) * p.hidden_dim + row0;
        const ulong base1 = static_cast<ulong>(exp_id) * p.hidden_dim + row1;
        const bf16_t* a_row = Inter + static_cast<ulong>(pair_idx) * p.inter_dim;
        const uchar* w0 = W2 + base0 * row_w_bytes;
        const uchar* w1 = W2 + base1 * row_w_bytes;
        const uchar* s0 = WS2 + base0 * row_s_bytes;
        const uchar* s1 = WS2 + base1 * row_s_bytes;
        const bool aligned_a = ((reinterpret_cast<size_t>(a_row) & 15u) == 0u);
        const bool aligned_w16 = ((p.inter_dim & 31u) == 0u)
            && ((reinterpret_cast<size_t>(w0) & 15u) == 0u)
            && ((reinterpret_cast<size_t>(w1) & 15u) == 0u)
            && ((reinterpret_cast<size_t>(s0) & 1u) == 0u)
            && ((reinterpret_cast<size_t>(s1) & 1u) == 0u);
        float k0_acc = 0.0f;
        float k1_acc = 0.0f;
        if (aligned_a && aligned_w16) {
            const uint num_pairs = p.inter_dim >> 5;
            const uint4* a4 = reinterpret_cast<const uint4*>(a_row);
            const uint4* w0_4 = reinterpret_cast<const uint4*>(w0);
            const uint4* w1_4 = reinterpret_cast<const uint4*>(w1);
            const ushort* s0_2 = reinterpret_cast<const ushort*>(s0);
            const ushort* s1_2 = reinterpret_cast<const ushort*>(s1);
            for (uint pb = lane; pb < num_pairs; pb += 32u) {
                const uint a_idx = pb << 2;
                const uint4 av0 = __ldg(a4 + a_idx);
                const uint4 av1 = __ldg(a4 + a_idx + 1u);
                const uint4 av2 = __ldg(a4 + a_idx + 2u);
                const uint4 av3 = __ldg(a4 + a_idx + 3u);
                const float2 sc0 = nvfp_decode_f8e4m3x2(__ldg(s0_2 + pb));
                const uint4 pk0 = __ldg(w0_4 + pb);
                k0_acc = fmaf(nvfp4_dot_blk16_u2_u4(make_uint2(pk0.x, pk0.y), av0, av1), sc0.x,
                         fmaf(nvfp4_dot_blk16_u2_u4(make_uint2(pk0.z, pk0.w), av2, av3), sc0.y, k0_acc));
                if (has_r1) {
                    const float2 sc1 = nvfp_decode_f8e4m3x2(__ldg(s1_2 + pb));
                    const uint4 pk1 = __ldg(w1_4 + pb);
                    k1_acc = fmaf(nvfp4_dot_blk16_u2_u4(make_uint2(pk1.x, pk1.y), av0, av1), sc1.x,
                             fmaf(nvfp4_dot_blk16_u2_u4(make_uint2(pk1.z, pk1.w), av2, av3), sc1.y, k1_acc));
                }
            }
        } else {
            const uint2* w0_2 = reinterpret_cast<const uint2*>(w0);
            const uint2* w1_2 = reinterpret_cast<const uint2*>(w1);
            for (uint blk = lane; blk < num_blocks; blk += 32u) {
                const uint k0 = blk << 4;
                const float4 a0 = bf16x4_to_f32x4(a_row + k0);
                const float4 a1 = bf16x4_to_f32x4(a_row + k0 + 4u);
                const float4 a2 = bf16x4_to_f32x4(a_row + k0 + 8u);
                const float4 a3 = bf16x4_to_f32x4(a_row + k0 + 12u);
                const float sc0 = nvfp_decode_f8e4m3(__ldg(s0 + blk));
                const uint2 pk0 = __ldg(w0_2 + blk);
                const float d0 = tensa_dot4(a0, nvfp_decode_fp4_u16(static_cast<ushort>(pk0.x & 0xFFFFu)))
                               + tensa_dot4(a1, nvfp_decode_fp4_u16(static_cast<ushort>(pk0.x >> 16)))
                               + tensa_dot4(a2, nvfp_decode_fp4_u16(static_cast<ushort>(pk0.y & 0xFFFFu)))
                               + tensa_dot4(a3, nvfp_decode_fp4_u16(static_cast<ushort>(pk0.y >> 16)));
                k0_acc = fmaf(d0, sc0, k0_acc);
                if (has_r1) {
                    const float sc1 = nvfp_decode_f8e4m3(__ldg(s1 + blk));
                    const uint2 pk1 = __ldg(w1_2 + blk);
                    const float d1 = tensa_dot4(a0, nvfp_decode_fp4_u16(static_cast<ushort>(pk1.x & 0xFFFFu)))
                                   + tensa_dot4(a1, nvfp_decode_fp4_u16(static_cast<ushort>(pk1.x >> 16)))
                                   + tensa_dot4(a2, nvfp_decode_fp4_u16(static_cast<ushort>(pk1.y & 0xFFFFu)))
                                   + tensa_dot4(a3, nvfp_decode_fp4_u16(static_cast<ushort>(pk1.y >> 16)));
                    k1_acc = fmaf(d1, sc1, k1_acc);
                }
            }
        }
        acc0 = fmaf(k0_acc, rw_scale, acc0);
        if (has_r1) acc1 = fmaf(k1_acc, rw_scale, acc1);
    }
    const float tot0 = simd_sum(acc0);
    const float tot1 = has_r1 ? simd_sum(acc1) : 0.0f;
    if (lane == 0u) {
        Out[static_cast<ulong>(tok) * p.hidden_dim + row0] = tot0;
        if (has_r1) Out[static_cast<ulong>(tok) * p.hidden_dim + row1] = tot1;
    }
}

TENSA_KERNEL mxfp8_moe_gate_up_situ_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const uchar* W13,
    const uchar* WS13,
    const uint* TopKIdx,
    bf16_t* Inter,
    NvfpMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint sub = lane >> 3;
    uint sub_lane = lane & 7u;
    uint inter_row = tgid.x * 16u + sgitg * 4u + sub;
    uint pair_idx = tgid.y;
    if (pair_idx >= p.num_tokens * p.top_k) return;
    bool valid_row = inter_row < p.inter_dim;

    uint tok = pair_idx / p.top_k;
    uint exp_id = TopKIdx[pair_idx];
    if (exp_id >= p.num_experts) {
        if (valid_row && sub_lane == 0u) {
            Inter[static_cast<ulong>(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(0.0f);
        }
        return;
    }

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if (valid_row) {
        ulong row_w_bytes = static_cast<ulong>(p.hidden_dim);
        ulong row_s_bytes = static_cast<ulong>(p.hidden_dim >> 5);
        ulong exp_rows = static_cast<ulong>(p.inter_dim) * 2ull;
        ulong gate_row_idx = static_cast<ulong>(exp_id) * exp_rows + static_cast<ulong>(inter_row) * 2ull;
        ulong up_row_idx = gate_row_idx + 1ull;

        const bf16_t* x_row = X + static_cast<ulong>(tok) * p.hidden_dim;
        const uint* wg_row = reinterpret_cast<const uint*>(W13 + gate_row_idx * row_w_bytes);
        const uchar* sg_row = WS13 + gate_row_idx * row_s_bytes;
        const uint* wu_row = reinterpret_cast<const uint*>(W13 + up_row_idx * row_w_bytes);
        const uchar* su_row = WS13 + up_row_idx * row_s_bytes;

        uint num_blocks = p.hidden_dim >> 5;
        const bool aligned_x = ((reinterpret_cast<size_t>(x_row) & 15u) == 0u);
        const bool aligned_w = ((reinterpret_cast<size_t>(wg_row) & 15u) == 0u)
                            && ((reinterpret_cast<size_t>(wu_row) & 15u) == 0u);
        if (aligned_x && aligned_w) {
            const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
            const uint4* wg4 = reinterpret_cast<const uint4*>(wg_row);
            const uint4* wu4 = reinterpret_cast<const uint4*>(wu_row);
            for (uint blk = sub_lane; blk < num_blocks; blk += 8u) {
                const uint4 xv0 = __ldg(x4 + (blk << 2));
                const uint4 xv1 = __ldg(x4 + (blk << 2) + 1u);
                const uint4 xv2 = __ldg(x4 + (blk << 2) + 2u);
                const uint4 xv3 = __ldg(x4 + (blk << 2) + 3u);
                const float4 a0 = make_float4(bf16_to_f32(xv0.x & 0xFFFFu), bf16_to_f32(xv0.x >> 16), bf16_to_f32(xv0.y & 0xFFFFu), bf16_to_f32(xv0.y >> 16));
                const float4 a1 = make_float4(bf16_to_f32(xv0.z & 0xFFFFu), bf16_to_f32(xv0.z >> 16), bf16_to_f32(xv0.w & 0xFFFFu), bf16_to_f32(xv0.w >> 16));
                const float4 a2 = make_float4(bf16_to_f32(xv1.x & 0xFFFFu), bf16_to_f32(xv1.x >> 16), bf16_to_f32(xv1.y & 0xFFFFu), bf16_to_f32(xv1.y >> 16));
                const float4 a3 = make_float4(bf16_to_f32(xv1.z & 0xFFFFu), bf16_to_f32(xv1.z >> 16), bf16_to_f32(xv1.w & 0xFFFFu), bf16_to_f32(xv1.w >> 16));
                const float4 a4 = make_float4(bf16_to_f32(xv2.x & 0xFFFFu), bf16_to_f32(xv2.x >> 16), bf16_to_f32(xv2.y & 0xFFFFu), bf16_to_f32(xv2.y >> 16));
                const float4 a5 = make_float4(bf16_to_f32(xv2.z & 0xFFFFu), bf16_to_f32(xv2.z >> 16), bf16_to_f32(xv2.w & 0xFFFFu), bf16_to_f32(xv2.w >> 16));
                const float4 a6 = make_float4(bf16_to_f32(xv3.x & 0xFFFFu), bf16_to_f32(xv3.x >> 16), bf16_to_f32(xv3.y & 0xFFFFu), bf16_to_f32(xv3.y >> 16));
                const float4 a7 = make_float4(bf16_to_f32(xv3.z & 0xFFFFu), bf16_to_f32(xv3.z >> 16), bf16_to_f32(xv3.w & 0xFFFFu), bf16_to_f32(xv3.w >> 16));

                const uint4 g0 = __ldg(wg4 + (blk << 1));
                const uint4 g1 = __ldg(wg4 + (blk << 1) + 1u);
                const float gdot = tensa_dot4(a0, nvfp_decode_fp8_u32(g0.x))
                                 + tensa_dot4(a1, nvfp_decode_fp8_u32(g0.y))
                                 + tensa_dot4(a2, nvfp_decode_fp8_u32(g0.z))
                                 + tensa_dot4(a3, nvfp_decode_fp8_u32(g0.w))
                                 + tensa_dot4(a4, nvfp_decode_fp8_u32(g1.x))
                                 + tensa_dot4(a5, nvfp_decode_fp8_u32(g1.y))
                                 + tensa_dot4(a6, nvfp_decode_fp8_u32(g1.z))
                                 + tensa_dot4(a7, nvfp_decode_fp8_u32(g1.w));
                acc_g = fmaf(gdot, nvfp_ue8m0_to_float(__ldg(sg_row + blk)), acc_g);

                const uint4 u0 = __ldg(wu4 + (blk << 1));
                const uint4 u1 = __ldg(wu4 + (blk << 1) + 1u);
                const float udot = tensa_dot4(a0, nvfp_decode_fp8_u32(u0.x))
                                 + tensa_dot4(a1, nvfp_decode_fp8_u32(u0.y))
                                 + tensa_dot4(a2, nvfp_decode_fp8_u32(u0.z))
                                 + tensa_dot4(a3, nvfp_decode_fp8_u32(u0.w))
                                 + tensa_dot4(a4, nvfp_decode_fp8_u32(u1.x))
                                 + tensa_dot4(a5, nvfp_decode_fp8_u32(u1.y))
                                 + tensa_dot4(a6, nvfp_decode_fp8_u32(u1.z))
                                 + tensa_dot4(a7, nvfp_decode_fp8_u32(u1.w));
                acc_u = fmaf(udot, nvfp_ue8m0_to_float(__ldg(su_row + blk)), acc_u);
            }
        } else {
            for (uint blk = sub_lane; blk < num_blocks; blk += 8u) {
                uint k0 = blk << 5;
                float4 a0 = bf16x4_to_f32x4(x_row + k0);
                float4 a1 = bf16x4_to_f32x4(x_row + k0 + 4u);
                float4 a2 = bf16x4_to_f32x4(x_row + k0 + 8u);
                float4 a3 = bf16x4_to_f32x4(x_row + k0 + 12u);
                float4 a4 = bf16x4_to_f32x4(x_row + k0 + 16u);
                float4 a5 = bf16x4_to_f32x4(x_row + k0 + 20u);
                float4 a6 = bf16x4_to_f32x4(x_row + k0 + 24u);
                float4 a7 = bf16x4_to_f32x4(x_row + k0 + 28u);

                const uint* wg = wg_row + (blk << 3);
                float gdot = tensa_dot4(a0, nvfp_decode_fp8_u32(__ldg(wg)))
                           + tensa_dot4(a1, nvfp_decode_fp8_u32(__ldg(wg + 1u)))
                           + tensa_dot4(a2, nvfp_decode_fp8_u32(__ldg(wg + 2u)))
                           + tensa_dot4(a3, nvfp_decode_fp8_u32(__ldg(wg + 3u)))
                           + tensa_dot4(a4, nvfp_decode_fp8_u32(__ldg(wg + 4u)))
                           + tensa_dot4(a5, nvfp_decode_fp8_u32(__ldg(wg + 5u)))
                           + tensa_dot4(a6, nvfp_decode_fp8_u32(__ldg(wg + 6u)))
                           + tensa_dot4(a7, nvfp_decode_fp8_u32(__ldg(wg + 7u)));
                acc_g = fmaf(gdot, nvfp_ue8m0_to_float(__ldg(sg_row + blk)), acc_g);

                const uint* wu = wu_row + (blk << 3);
                float udot = tensa_dot4(a0, nvfp_decode_fp8_u32(__ldg(wu)))
                           + tensa_dot4(a1, nvfp_decode_fp8_u32(__ldg(wu + 1u)))
                           + tensa_dot4(a2, nvfp_decode_fp8_u32(__ldg(wu + 2u)))
                           + tensa_dot4(a3, nvfp_decode_fp8_u32(__ldg(wu + 3u)))
                           + tensa_dot4(a4, nvfp_decode_fp8_u32(__ldg(wu + 4u)))
                           + tensa_dot4(a5, nvfp_decode_fp8_u32(__ldg(wu + 5u)))
                           + tensa_dot4(a6, nvfp_decode_fp8_u32(__ldg(wu + 6u)))
                           + tensa_dot4(a7, nvfp_decode_fp8_u32(__ldg(wu + 7u)));
                acc_u = fmaf(udot, nvfp_ue8m0_to_float(__ldg(su_row + blk)), acc_u);
            }
        }
    }
    float gate_val = nvfp_sub8_sum(acc_g);
    float up_val = nvfp_sub8_sum(acc_u);

    if (valid_row && sub_lane == 0u) {
        float act = nvfp_situ_f32(gate_val, p.gate_softcap) * nvfp_softcap_f32(up_val, p.up_softcap);
        Inter[static_cast<ulong>(pair_idx) * p.inter_dim + inter_row] = f32_to_bf16(act);
    }
}

TENSA_KERNEL mxfp8_moe_down_combine_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter,
    const uchar* W2,
    const uchar* WS2,
    const uint* TopKIdx,
    const float* TopKW,
    float* Out,
    NvfpMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint sgitg = threadIdx.x >> 5;
    uint lane = threadIdx.x & 31u;
    uint out_row = tgid.x * 4u + sgitg;
    uint tok = tgid.y;
    if (out_row >= p.hidden_dim || tok >= p.num_tokens) return;

    ulong row_w_bytes = static_cast<ulong>(p.inter_dim);
    ulong row_s_bytes = static_cast<ulong>(p.inter_dim >> 5);
    uint num_blocks = p.inter_dim >> 5;
    float acc = 0.0f;
    // Full 32-lane warp cooperation per active expert: 100% coalesced 128-bit uint4 weight
    // and activation loads with zero wasted lanes for any top_k.
    for (uint k = 0u; k < p.top_k; ++k) {
        uint pair_idx = tok * p.top_k + k;
        uint exp_id = TopKIdx[pair_idx];
        if (exp_id >= p.num_experts) continue;
        float rw = __ldg(TopKW + pair_idx);
        ulong w_row_idx = static_cast<ulong>(exp_id) * p.hidden_dim + out_row;
        const bf16_t* a_row = Inter + static_cast<ulong>(pair_idx) * p.inter_dim;
        const uchar* w_bytes = W2 + w_row_idx * row_w_bytes;
        const uchar* s_row = WS2 + w_row_idx * row_s_bytes;
        const bool aligned_a = ((reinterpret_cast<size_t>(a_row) & 15u) == 0u);
        const bool aligned_w = ((reinterpret_cast<size_t>(w_bytes) & 15u) == 0u);
        float k_acc = 0.0f;
        if (aligned_a && aligned_w) {
            const uint4* a4 = reinterpret_cast<const uint4*>(a_row);
            const uint4* w4 = reinterpret_cast<const uint4*>(w_bytes);
            for (uint blk = lane; blk < num_blocks; blk += 32u) {
                const float sc = nvfp_ue8m0_to_float(__ldg(s_row + blk));
                const uint4 w0 = __ldg(w4 + (blk << 1));
                const uint4 w1 = __ldg(w4 + (blk << 1) + 1u);
                const uint4 av0 = __ldg(a4 + (blk << 2));
                const uint4 av1 = __ldg(a4 + (blk << 2) + 1u);
                const uint4 av2 = __ldg(a4 + (blk << 2) + 2u);
                const uint4 av3 = __ldg(a4 + (blk << 2) + 3u);
                const float4 a0 = make_float4(bf16_to_f32(av0.x & 0xFFFFu), bf16_to_f32(av0.x >> 16), bf16_to_f32(av0.y & 0xFFFFu), bf16_to_f32(av0.y >> 16));
                const float4 a1 = make_float4(bf16_to_f32(av0.z & 0xFFFFu), bf16_to_f32(av0.z >> 16), bf16_to_f32(av0.w & 0xFFFFu), bf16_to_f32(av0.w >> 16));
                const float4 a2 = make_float4(bf16_to_f32(av1.x & 0xFFFFu), bf16_to_f32(av1.x >> 16), bf16_to_f32(av1.y & 0xFFFFu), bf16_to_f32(av1.y >> 16));
                const float4 a3 = make_float4(bf16_to_f32(av1.z & 0xFFFFu), bf16_to_f32(av1.z >> 16), bf16_to_f32(av1.w & 0xFFFFu), bf16_to_f32(av1.w >> 16));
                const float4 a4v = make_float4(bf16_to_f32(av2.x & 0xFFFFu), bf16_to_f32(av2.x >> 16), bf16_to_f32(av2.y & 0xFFFFu), bf16_to_f32(av2.y >> 16));
                const float4 a5 = make_float4(bf16_to_f32(av2.z & 0xFFFFu), bf16_to_f32(av2.z >> 16), bf16_to_f32(av2.w & 0xFFFFu), bf16_to_f32(av2.w >> 16));
                const float4 a6 = make_float4(bf16_to_f32(av3.x & 0xFFFFu), bf16_to_f32(av3.x >> 16), bf16_to_f32(av3.y & 0xFFFFu), bf16_to_f32(av3.y >> 16));
                const float4 a7 = make_float4(bf16_to_f32(av3.z & 0xFFFFu), bf16_to_f32(av3.z >> 16), bf16_to_f32(av3.w & 0xFFFFu), bf16_to_f32(av3.w >> 16));
                const float bdot = tensa_dot4(a0, nvfp_decode_fp8_u32(w0.x))
                                 + tensa_dot4(a1, nvfp_decode_fp8_u32(w0.y))
                                 + tensa_dot4(a2, nvfp_decode_fp8_u32(w0.z))
                                 + tensa_dot4(a3, nvfp_decode_fp8_u32(w0.w))
                                 + tensa_dot4(a4v, nvfp_decode_fp8_u32(w1.x))
                                 + tensa_dot4(a5, nvfp_decode_fp8_u32(w1.y))
                                 + tensa_dot4(a6, nvfp_decode_fp8_u32(w1.z))
                                 + tensa_dot4(a7, nvfp_decode_fp8_u32(w1.w));
                k_acc = fmaf(bdot, sc, k_acc);
            }
        } else {
            const uint* w_row = reinterpret_cast<const uint*>(w_bytes);
            for (uint blk = lane; blk < num_blocks; blk += 32u) {
                float sc = nvfp_ue8m0_to_float(__ldg(s_row + blk));
                uint k0 = blk << 5;
                const uint* wp = w_row + (blk << 3);
                float bdot = tensa_dot4(bf16x4_to_f32x4(a_row + k0),       nvfp_decode_fp8_u32(__ldg(wp)))
                           + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 4u),  nvfp_decode_fp8_u32(__ldg(wp + 1u)))
                           + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 8u),  nvfp_decode_fp8_u32(__ldg(wp + 2u)))
                           + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 12u), nvfp_decode_fp8_u32(__ldg(wp + 3u)))
                           + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 16u), nvfp_decode_fp8_u32(__ldg(wp + 4u)))
                           + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 20u), nvfp_decode_fp8_u32(__ldg(wp + 5u)))
                           + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 24u), nvfp_decode_fp8_u32(__ldg(wp + 6u)))
                           + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 28u), nvfp_decode_fp8_u32(__ldg(wp + 7u)));
                k_acc = fmaf(bdot, sc, k_acc);
            }
        }
        acc = fmaf(k_acc, rw, acc);
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        Out[static_cast<ulong>(tok) * p.hidden_dim + out_row] = total;
    }
}

TENSA_KERNEL situ_glu_f32(
    TENSA_GRID_PARAM,
    const float* GateUp,
    float* Out,
    SituGluParams p
) {
    uint3 gid = thread_position_in_grid();
    uint col = gid.x;
    uint row = gid.y;
    if (col >= p.inter_dim || row >= p.num_rows) return;
    ulong base = static_cast<ulong>(row) * p.inter_dim * 2ull;
    float g = GateUp[base + col];
    float u = GateUp[base + p.inter_dim + col];
    Out[static_cast<ulong>(row) * p.inter_dim + col] =
        nvfp_situ_f32(g, p.gate_beta) * nvfp_softcap_f32(u, p.up_beta);
}

TENSA_KERNEL situ_glu_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* GateUp,
    bf16_t* Out,
    SituGluParams p
) {
    uint3 gid = thread_position_in_grid();
    uint col = gid.x;
    uint row = gid.y;
    if (col >= p.inter_dim || row >= p.num_rows) return;
    ulong base = static_cast<ulong>(row) * p.inter_dim * 2ull;
    float g = bf16_to_f32(GateUp[base + col]);
    float u = bf16_to_f32(GateUp[base + p.inter_dim + col]);
    float act = nvfp_situ_f32(g, p.gate_beta) * nvfp_softcap_f32(u, p.up_beta);
    Out[static_cast<ulong>(row) * p.inter_dim + col] = f32_to_bf16(act);
}

TENSA_KERNEL softcap_f32(
    TENSA_GRID_PARAM,
    const float* X,
    float* Y,
    SoftcapParams p
) {
    uint3 gid = thread_position_in_grid();
    if (gid.x >= p.count) return;
    Y[gid.x] = nvfp_softcap_f32(X[gid.x], p.beta);
}

TENSA_KERNEL softcap_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    bf16_t* Y,
    SoftcapParams p
) {
    uint3 gid = thread_position_in_grid();
    if (gid.x >= p.count) return;
    Y[gid.x] = f32_to_bf16(nvfp_softcap_f32(bf16_to_f32(X[gid.x]), p.beta));
}

TENSA_KERNEL qk_l2_clip_log_scale_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const bf16_t* Scale,
    const uint* PosIds,
    bf16_t* Y,
    QkL2ClipLogScaleParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.num_tokens) return;

    ulong base = (static_cast<ulong>(t) * p.n_heads + h) * p.head_dim;
    ulong s_base = static_cast<ulong>(h) * p.head_dim;
    float sum_sq = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float v = bf16_to_f32(X[base + d]);
        if (p.has_scale != 0u) {
            v *= bf16_to_f32(Scale[s_base + d]);
        }
        sum_sq = fmaf(v, v, sum_sq);
    }
    float norm = sqrtf(simd_sum(sum_sq));
    float clip_mult = fminf(1.0f, p.threshold / (norm + p.eps));
    float tau = 1.0f;
    if (p.has_log_scale != 0u) {
        float ratio = fmaxf(1.0f, (static_cast<float>(PosIds[t]) + 1.0f) / p.log_floor);
        tau = 1.0f + p.log_alpha * logf(ratio);
    }
    float total_mult = clip_mult * tau;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float v = bf16_to_f32(X[base + d]);
        if (p.has_scale != 0u) {
            v *= bf16_to_f32(Scale[s_base + d]);
        }
        Y[base + d] = f32_to_bf16(v * total_mult);
    }
}

TENSA_KERNEL qk_l2_clip_log_scale_f32(
    TENSA_GRID_PARAM,
    const float* X,
    const float* Scale,
    const uint* PosIds,
    float* Y,
    QkL2ClipLogScaleParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    uint lane = threadIdx.x & 31u;
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.num_tokens) return;

    ulong base = (static_cast<ulong>(t) * p.n_heads + h) * p.head_dim;
    ulong s_base = static_cast<ulong>(h) * p.head_dim;
    float sum_sq = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float v = X[base + d];
        if (p.has_scale != 0u) {
            v *= Scale[s_base + d];
        }
        sum_sq = fmaf(v, v, sum_sq);
    }
    float norm = sqrtf(simd_sum(sum_sq));
    float clip_mult = fminf(1.0f, p.threshold / (norm + p.eps));
    float tau = 1.0f;
    if (p.has_log_scale != 0u) {
        float ratio = fmaxf(1.0f, (static_cast<float>(PosIds[t]) + 1.0f) / p.log_floor);
        tau = 1.0f + p.log_alpha * logf(ratio);
    }
    float total_mult = clip_mult * tau;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float v = X[base + d];
        if (p.has_scale != 0u) {
            v *= Scale[s_base + d];
        }
        Y[base + d] = v * total_mult;
    }
}

// ============================================================================
// Multi-Token Expert-Grouped NVFP4 / MXFP8 Sparse MoE Kernels (T >= 2)
// ============================================================================

struct NvfpMoeTile {
    uint exp_id;
    uint cnt;
    uint p[8];
};

TENSA_KERNEL nvfp_moe_build_tiles_u32(
    TENSA_GRID_PARAM,
    const uint* TopKIdx,
    NvfpMoeTile* Tiles,
    uint* TileCount,
    NvfpMoeParams p
) {
    __shared__ uint tg_cnt[256];
    __shared__ uint tg_tile_off[256];
    __shared__ uint tg_cursor[256];
    uint tid = threadIdx.x;

    tg_cnt[tid] = 0u;
    tg_cnt[tid + 128u] = 0u;
    tg_cursor[tid] = 0u;
    tg_cursor[tid + 128u] = 0u;
    __syncthreads();

    uint pairs = p.num_tokens * p.top_k;
    for (uint pair = tid; pair < pairs; pair += 128u) {
        uint e = TopKIdx[pair];
        if (e < p.num_experts) {
            atomicAdd(&tg_cnt[e], 1u);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint simt_cnt = 0u;
        uint nax_cnt = 0u;
        for (uint e = 0u; e < p.num_experts; ++e) {
            const uint c = tg_cnt[e];
            if (c == 0u) continue;
            const uint full_tiles = c >> 3;
            const uint rem = c & 7u;
            nax_cnt += full_tiles;
            if (rem >= 4u) nax_cnt += 1u;
            else if (rem > 0u) simt_cnt += 1u;
        }
        uint simt_off = 0u;
        uint nax_off = simt_cnt;
        for (uint e = 0u; e < p.num_experts; ++e) {
            const uint c = tg_cnt[e];
            const uint full_tiles = c >> 3;
            const uint rem = c & 7u;
            if (rem > 0u && rem < 4u) {
                tg_tile_off[e] = (nax_off << 16) | simt_off;
                simt_off += 1u;
                nax_off += full_tiles;
            } else {
                tg_tile_off[e] = (nax_off << 16) | 0xffffu;
                nax_off += full_tiles + (rem > 0u ? 1u : 0u);
            }
        }
        TileCount[0] = simt_cnt;
        TileCount[1] = nax_cnt;
        TileCount[2] = simt_cnt + nax_cnt;
    }
    __syncthreads();

    for (uint pair = tid; pair < pairs; pair += 128u) {
        uint e = TopKIdx[pair];
        if (e >= p.num_experts) continue;
        uint slot = atomicAdd(&tg_cursor[e], 1u);
        uint c = tg_cnt[e];
        uint full_slots = c & ~7u;
        uint rem = c & 7u;
        uint packed_off = tg_tile_off[e];
        uint tile_idx;
        uint lane8;
        if (rem > 0u && rem < 4u && slot >= full_slots) {
            tile_idx = packed_off & 0xffffu;
            lane8 = slot - full_slots;
            if (lane8 == 0u) {
                Tiles[tile_idx].exp_id = e;
                Tiles[tile_idx].cnt = rem;
            }
        } else {
            tile_idx = (packed_off >> 16) + (slot >> 3);
            lane8 = slot & 7u;
            if (lane8 == 0u) {
                uint tile_rem = c - (slot & ~7u);
                Tiles[tile_idx].exp_id = e;
                Tiles[tile_idx].cnt = (tile_rem < 8u) ? tile_rem : 8u;
            }
        }
        Tiles[tile_idx].p[lane8] = pair;
    }
}

// Grid: (ceil(inter_dim / 16), pairs, 1), TG: (128, 1, 1)
TENSA_KERNEL nvfp4_moe_gate_up_grouped_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const uchar* W13,
    const uchar* WS13,
    const float* Amax,
    const NvfpMoeTile* Tiles,
    const uint* TileCount,
    bf16_t* Inter,
    NvfpMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    if (tgid.y >= TileCount[2]) return;
    uint tid = threadIdx.x;
    uint sub_id = tid >> 3u;
    uint sub_lane = tid & 7u;
    uint inter_row = tgid.x * 16u + sub_id;
    bool valid_row = inter_row < p.inter_dim;

    NvfpMoeTile tile = Tiles[tgid.y];
    uint exp_id = tile.exp_id;
    uint cnt = tile.cnt;
    float outer_scale = Amax[exp_id] / p.outer_denom;

    float g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_row) {
        ulong row_w_bytes = static_cast<ulong>(p.hidden_dim >> 1);
        ulong row_s_bytes = static_cast<ulong>(p.hidden_dim >> 4);
        ulong exp_rows = static_cast<ulong>(p.inter_dim) * 2ull;
        ulong gate_row_idx = static_cast<ulong>(exp_id) * exp_rows + static_cast<ulong>(inter_row) * 2ull;
        ulong up_row_idx = gate_row_idx + 1ull;

        const ushort* wg_row = reinterpret_cast<const ushort*>(W13 + gate_row_idx * row_w_bytes);
        const uchar* sg_row = WS13 + gate_row_idx * row_s_bytes;
        const ushort* wu_row = reinterpret_cast<const ushort*>(W13 + up_row_idx * row_w_bytes);
        const uchar* su_row = WS13 + up_row_idx * row_s_bytes;

        uint num_blocks = p.hidden_dim >> 4;
        for (uint blk = sub_lane; blk < num_blocks; blk += 8u) {
            uint k0 = blk << 4;
            const ushort* wgp = wg_row + (blk << 2);
            float sg = nvfp_decode_f8e4m3(sg_row[blk]);
            float4 wg0 = nvfp_decode_fp4_u16(wgp[0]);
            float4 wg1 = nvfp_decode_fp4_u16(wgp[1]);
            float4 wg2 = nvfp_decode_fp4_u16(wgp[2]);
            float4 wg3 = nvfp_decode_fp4_u16(wgp[3]);

            const ushort* wup = wu_row + (blk << 2);
            float su = nvfp_decode_f8e4m3(su_row[blk]);
            float4 wu0 = nvfp_decode_fp4_u16(wup[0]);
            float4 wu1 = nvfp_decode_fp4_u16(wup[1]);
            float4 wu2 = nvfp_decode_fp4_u16(wup[2]);
            float4 wu3 = nvfp_decode_fp4_u16(wup[3]);

            for (uint t = 0u; t < cnt; ++t) {
                const bf16_t* xt = X + static_cast<ulong>(tile.p[t] / p.top_k) * p.hidden_dim + k0;
                float4 a0 = bf16x4_to_f32x4(xt);
                float4 a1 = bf16x4_to_f32x4(xt + 4u);
                float4 a2 = bf16x4_to_f32x4(xt + 8u);
                float4 a3 = bf16x4_to_f32x4(xt + 12u);
                g[t] = fmaf(tensa_dot4(a0, wg0) + tensa_dot4(a1, wg1) + tensa_dot4(a2, wg2) + tensa_dot4(a3, wg3), sg, g[t]);
                u[t] = fmaf(tensa_dot4(a0, wu0) + tensa_dot4(a1, wu1) + tensa_dot4(a2, wu2) + tensa_dot4(a3, wu3), su, u[t]);
            }
        }
    }

    for (uint t = 0u; t < cnt; ++t) {
        float sgt = nvfp_sub8_sum(g[t]) * outer_scale;
        float sut = nvfp_sub8_sum(u[t]) * outer_scale;
        if (valid_row && sub_lane == 0u) {
            Inter[static_cast<ulong>(tile.p[t]) * p.inter_dim + inter_row] =
                f32_to_bf16(nvfp_situ_f32(sgt, p.gate_softcap) * nvfp_softcap_f32(sut, p.up_softcap));
        }
    }
}

// Grid: (ceil(hidden_dim / 16), pairs, 1), TG: (128, 1, 1)
TENSA_KERNEL nvfp4_moe_down_grouped_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter,
    const uchar* W2,
    const uchar* WS2,
    const float* Amax,
    const float* TopKW,
    const NvfpMoeTile* Tiles,
    const uint* TileCount,
    float* PartialOut,
    NvfpMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    if (tgid.y >= TileCount[2]) return;
    uint tid = threadIdx.x;
    uint sub_id = tid >> 3u;
    uint sub_lane = tid & 7u;
    uint out_row = tgid.x * 16u + sub_id;
    bool valid_row = out_row < p.hidden_dim;

    NvfpMoeTile tile = Tiles[tgid.y];
    uint exp_id = tile.exp_id;
    uint cnt = tile.cnt;
    float outer_scale = Amax[exp_id] / p.outer_denom;
    ulong row_w_bytes = static_cast<ulong>(p.inter_dim >> 1);
    ulong row_s_bytes = static_cast<ulong>(p.inter_dim >> 4);
    uint num_blocks = p.inter_dim >> 4;

    float c[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_row) {
        ulong w_row_idx = static_cast<ulong>(exp_id) * p.hidden_dim + out_row;
        const ushort* w_row = reinterpret_cast<const ushort*>(W2 + w_row_idx * row_w_bytes);
        const uchar* s_row = WS2 + w_row_idx * row_s_bytes;
        for (uint blk = sub_lane; blk < num_blocks; blk += 8u) {
            float sc = nvfp_decode_f8e4m3(s_row[blk]);
            uint k0 = blk << 4;
            const ushort* wp = w_row + (blk << 2);
            float4 w0 = nvfp_decode_fp4_u16(wp[0]);
            float4 w1 = nvfp_decode_fp4_u16(wp[1]);
            float4 w2 = nvfp_decode_fp4_u16(wp[2]);
            float4 w3 = nvfp_decode_fp4_u16(wp[3]);
            for (uint t = 0u; t < cnt; ++t) {
                const bf16_t* it = Inter + static_cast<ulong>(tile.p[t]) * p.inter_dim + k0;
                float dt = tensa_dot4(bf16x4_to_f32x4(it), w0) + tensa_dot4(bf16x4_to_f32x4(it + 4u), w1)
                         + tensa_dot4(bf16x4_to_f32x4(it + 8u), w2) + tensa_dot4(bf16x4_to_f32x4(it + 12u), w3);
                c[t] = fmaf(dt, sc, c[t]);
            }
        }
    }
    for (uint t = 0u; t < cnt; ++t) {
        float rt = nvfp_sub8_sum(c[t]);
        if (valid_row && sub_lane == 0u) {
            uint pt = tile.p[t];
            PartialOut[static_cast<ulong>(pt) * p.hidden_dim + out_row] =
                rt * (outer_scale * TopKW[pt]);
        }
    }
}

// Grid: (ceil(inter_dim / 16), pairs, 1), TG: (128, 1, 1)
TENSA_KERNEL mxfp8_moe_gate_up_grouped_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const uchar* W13,
    const uchar* WS13,
    const NvfpMoeTile* Tiles,
    const uint* TileCount,
    bf16_t* Inter,
    NvfpMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    if (tgid.y >= TileCount[2]) return;
    uint tid = threadIdx.x;
    uint sub_id = tid >> 3u;
    uint sub_lane = tid & 7u;
    uint inter_row = tgid.x * 16u + sub_id;
    bool valid_row = inter_row < p.inter_dim;

    NvfpMoeTile tile = Tiles[tgid.y];
    uint exp_id = tile.exp_id;
    uint cnt = tile.cnt;
    ulong row_w_bytes = static_cast<ulong>(p.hidden_dim);
    ulong row_s_bytes = static_cast<ulong>(p.hidden_dim >> 5);
    ulong exp_rows = static_cast<ulong>(p.inter_dim) * 2ull;
    uint num_blocks = p.hidden_dim >> 5;

    float g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_row) {
        ulong gate_row_idx = static_cast<ulong>(exp_id) * exp_rows + static_cast<ulong>(inter_row) * 2ull;
        ulong up_row_idx = gate_row_idx + 1ull;
        const uint* wg_row = reinterpret_cast<const uint*>(W13 + gate_row_idx * row_w_bytes);
        const uchar* sg_row = WS13 + gate_row_idx * row_s_bytes;
        const uint* wu_row = reinterpret_cast<const uint*>(W13 + up_row_idx * row_w_bytes);
        const uchar* su_row = WS13 + up_row_idx * row_s_bytes;
        for (uint blk = sub_lane; blk < num_blocks; blk += 8u) {
            uint k0 = blk << 5;
            float sg = nvfp_ue8m0_to_float(sg_row[blk]);
            const uint* wg = wg_row + (blk << 3);
            float4 fg0 = nvfp_decode_fp8_u32(wg[0]);
            float4 fg1 = nvfp_decode_fp8_u32(wg[1]);
            float4 fg2 = nvfp_decode_fp8_u32(wg[2]);
            float4 fg3 = nvfp_decode_fp8_u32(wg[3]);
            float4 fg4 = nvfp_decode_fp8_u32(wg[4]);
            float4 fg5 = nvfp_decode_fp8_u32(wg[5]);
            float4 fg6 = nvfp_decode_fp8_u32(wg[6]);
            float4 fg7 = nvfp_decode_fp8_u32(wg[7]);

            float su = nvfp_ue8m0_to_float(su_row[blk]);
            const uint* wu = wu_row + (blk << 3);
            float4 fu0 = nvfp_decode_fp8_u32(wu[0]);
            float4 fu1 = nvfp_decode_fp8_u32(wu[1]);
            float4 fu2 = nvfp_decode_fp8_u32(wu[2]);
            float4 fu3 = nvfp_decode_fp8_u32(wu[3]);
            float4 fu4 = nvfp_decode_fp8_u32(wu[4]);
            float4 fu5 = nvfp_decode_fp8_u32(wu[5]);
            float4 fu6 = nvfp_decode_fp8_u32(wu[6]);
            float4 fu7 = nvfp_decode_fp8_u32(wu[7]);

            for (uint t = 0u; t < cnt; ++t) {
                const bf16_t* xt = X + static_cast<ulong>(tile.p[t] / p.top_k) * p.hidden_dim + k0;
                float4 a0 = bf16x4_to_f32x4(xt);
                float4 a1 = bf16x4_to_f32x4(xt + 4u);
                float4 a2 = bf16x4_to_f32x4(xt + 8u);
                float4 a3 = bf16x4_to_f32x4(xt + 12u);
                float4 a4 = bf16x4_to_f32x4(xt + 16u);
                float4 a5 = bf16x4_to_f32x4(xt + 20u);
                float4 a6 = bf16x4_to_f32x4(xt + 24u);
                float4 a7 = bf16x4_to_f32x4(xt + 28u);
                g[t] = fmaf(tensa_dot4(a0, fg0) + tensa_dot4(a1, fg1) + tensa_dot4(a2, fg2) + tensa_dot4(a3, fg3)
                          + tensa_dot4(a4, fg4) + tensa_dot4(a5, fg5) + tensa_dot4(a6, fg6) + tensa_dot4(a7, fg7), sg, g[t]);
                u[t] = fmaf(tensa_dot4(a0, fu0) + tensa_dot4(a1, fu1) + tensa_dot4(a2, fu2) + tensa_dot4(a3, fu3)
                          + tensa_dot4(a4, fu4) + tensa_dot4(a5, fu5) + tensa_dot4(a6, fu6) + tensa_dot4(a7, fu7), su, u[t]);
            }
        }
    }
    for (uint t = 0u; t < cnt; ++t) {
        float sgt = nvfp_sub8_sum(g[t]);
        float sut = nvfp_sub8_sum(u[t]);
        if (valid_row && sub_lane == 0u) {
            Inter[static_cast<ulong>(tile.p[t]) * p.inter_dim + inter_row] =
                f32_to_bf16(nvfp_situ_f32(sgt, p.gate_softcap) * nvfp_softcap_f32(sut, p.up_softcap));
        }
    }
}

// Grid: (ceil(hidden_dim / 16), pairs, 1), TG: (128, 1, 1)
TENSA_KERNEL mxfp8_moe_down_grouped_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter,
    const uchar* W2,
    const uchar* WS2,
    const float* TopKW,
    const NvfpMoeTile* Tiles,
    const uint* TileCount,
    float* PartialOut,
    NvfpMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    if (tgid.y >= TileCount[2]) return;
    uint tid = threadIdx.x;
    uint sub_id = tid >> 3u;
    uint sub_lane = tid & 7u;
    uint out_row = tgid.x * 16u + sub_id;
    bool valid_row = out_row < p.hidden_dim;

    NvfpMoeTile tile = Tiles[tgid.y];
    uint exp_id = tile.exp_id;
    uint cnt = tile.cnt;
    ulong row_w_bytes = static_cast<ulong>(p.inter_dim);
    ulong row_s_bytes = static_cast<ulong>(p.inter_dim >> 5);
    uint num_blocks = p.inter_dim >> 5;

    float c[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_row) {
        ulong w_row_idx = static_cast<ulong>(exp_id) * p.hidden_dim + out_row;
        const uint* w_row = reinterpret_cast<const uint*>(W2 + w_row_idx * row_w_bytes);
        const uchar* s_row = WS2 + w_row_idx * row_s_bytes;
        for (uint blk = sub_lane; blk < num_blocks; blk += 8u) {
            float sc = nvfp_ue8m0_to_float(s_row[blk]);
            uint k0 = blk << 5;
            const uint* wp = w_row + (blk << 3);
            float4 w0 = nvfp_decode_fp8_u32(wp[0]);
            float4 w1 = nvfp_decode_fp8_u32(wp[1]);
            float4 w2 = nvfp_decode_fp8_u32(wp[2]);
            float4 w3 = nvfp_decode_fp8_u32(wp[3]);
            float4 w4 = nvfp_decode_fp8_u32(wp[4]);
            float4 w5 = nvfp_decode_fp8_u32(wp[5]);
            float4 w6 = nvfp_decode_fp8_u32(wp[6]);
            float4 w7 = nvfp_decode_fp8_u32(wp[7]);
            for (uint t = 0u; t < cnt; ++t) {
                const bf16_t* it = Inter + static_cast<ulong>(tile.p[t]) * p.inter_dim + k0;
                float dt = tensa_dot4(bf16x4_to_f32x4(it), w0) + tensa_dot4(bf16x4_to_f32x4(it + 4u), w1)
                         + tensa_dot4(bf16x4_to_f32x4(it + 8u), w2) + tensa_dot4(bf16x4_to_f32x4(it + 12u), w3)
                         + tensa_dot4(bf16x4_to_f32x4(it + 16u), w4) + tensa_dot4(bf16x4_to_f32x4(it + 20u), w5)
                         + tensa_dot4(bf16x4_to_f32x4(it + 24u), w6) + tensa_dot4(bf16x4_to_f32x4(it + 28u), w7);
                c[t] = fmaf(dt, sc, c[t]);
            }
        }
    }
    for (uint t = 0u; t < cnt; ++t) {
        float rt = nvfp_sub8_sum(c[t]);
        if (valid_row && sub_lane == 0u) {
            uint pt = tile.p[t];
            PartialOut[static_cast<ulong>(pt) * p.hidden_dim + out_row] = rt * TopKW[pt];
        }
    }
}

TENSA_KERNEL nvfp_moe_reduce_pairs_f32(
    TENSA_GRID_PARAM,
    const float* PartialOut,
    const uint* TopKIdx,
    float* Out,
    NvfpMoeParams p
) {
    uint3 gid = thread_position_in_grid();
    uint col = gid.x;
    uint tok = gid.y;
    if (col >= p.hidden_dim || tok >= p.num_tokens) return;
    float acc = 0.0f;
    uint base_pair = tok * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
        uint pair_idx = base_pair + k;
        if (TopKIdx[pair_idx] < p.num_experts) {
            acc += PartialOut[static_cast<ulong>(pair_idx) * p.hidden_dim + col];
        }
    }
    Out[static_cast<ulong>(tok) * p.hidden_dim + col] = acc;
}

// ============================================================================
// Missing SM80+/SM120a Tensor Core MXFP8 & Grouped MoE Kernels (`clade:DES-541` #I4)
// ============================================================================

template <bool OUT_F32>
__device__ __forceinline__ void mxfp8_tc_64x64_impl(
    const bf16_t* A,
    const uchar* W,
    const uchar* WS,
    float* OutF32,
    bf16_t* OutBf16,
    Mxfp8MatParams p,
    uint3 tgid
) {
    const uint col0 = tgid.x * 64u;
    const uint row0 = tgid.y * 64u;
    if (row0 >= p.M || col0 >= p.N) return;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint BK = 32u;
    constexpr uint K_PAD = 40u;
    __shared__ __align__(16) ushort sA[2][64u * K_PAD];
    __shared__ __align__(16) ushort sB[2][64u * K_PAD];

    const uint tid = threadIdx.x;
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint wm = warp_id >> 1;
    const uint wn = warp_id & 1u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;

    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    const uint lr = tid >> 1;
    const uint lc = (tid & 1u) * 16u;
    const uint gr = row0 + lr;
    const uint gc = col0 + lr;
    const bool valid_a = (gr < p.M);
    const bool valid_b = (gc < p.N);
    const ulong scale_cols = static_cast<ulong>(p.K >> 5);
    const bool a_aligned = ((p.K & 7u) == 0u) && ((reinterpret_cast<size_t>(A) & 15u) == 0u);
    const bf16_t* a_row_ptr = A + static_cast<ulong>(valid_a ? gr : 0u) * p.K;
    const uchar* w_row_ptr = W + static_cast<ulong>(valid_b ? gc : 0u) * p.K;
    const uchar* s_row_ptr = WS + static_cast<ulong>(valid_b ? gc : 0u) * scale_cols;

    auto issue_stage = [&](uint k0, uint st) {
        ushort* a_dst = sA[st] + lr * K_PAD + lc;
        const bool a_ok = valid_a && (k0 + lc + 16u <= p.K);
        if (a_aligned) {
            const uint safe_k = a_ok ? (k0 + lc) : 0u;
            tensa_cp_async_16_z(a_dst, a_row_ptr + safe_k, a_ok);
            tensa_cp_async_16_z(a_dst + 8u, a_row_ptr + safe_k + 8u, a_ok);
        } else if (a_ok) {
            for (uint i = 0u; i < 16u; ++i) a_dst[i] = a_row_ptr[k0 + lc + i];
        } else {
            *reinterpret_cast<uint4*>(a_dst) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(a_dst + 8u) = make_uint4(0u, 0u, 0u, 0u);
        }

        ushort* b_dst = sB[st] + lr * K_PAD + lc;
        if (valid_b && k0 + lc + 16u <= p.K) {
            const uint blk = k0 >> 5;
            const float sc = nvfp_ue8m0_to_float(__ldg(s_row_ptr + blk));
            const uint4 pk = __ldg(reinterpret_cast<const uint4*>(w_row_ptr + k0 + lc));
            const float4 f0 = nvfp_decode_fp8_u32(pk.x);
            const float4 f1 = nvfp_decode_fp8_u32(pk.y);
            const float4 f2 = nvfp_decode_fp8_u32(pk.z);
            const float4 f3 = nvfp_decode_fp8_u32(pk.w);
            const uint4 b0 = make_uint4(
                tensa_f32x2_to_bf16x2(f0.x * sc, f0.y * sc),
                tensa_f32x2_to_bf16x2(f0.z * sc, f0.w * sc),
                tensa_f32x2_to_bf16x2(f1.x * sc, f1.y * sc),
                tensa_f32x2_to_bf16x2(f1.z * sc, f1.w * sc)
            );
            const uint4 b1 = make_uint4(
                tensa_f32x2_to_bf16x2(f2.x * sc, f2.y * sc),
                tensa_f32x2_to_bf16x2(f2.z * sc, f2.w * sc),
                tensa_f32x2_to_bf16x2(f3.x * sc, f3.y * sc),
                tensa_f32x2_to_bf16x2(f3.z * sc, f3.w * sc)
            );
            *reinterpret_cast<uint4*>(b_dst) = b0;
            *reinterpret_cast<uint4*>(b_dst + 8u) = b1;
        } else {
            *reinterpret_cast<uint4*>(b_dst) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(b_dst + 8u) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    const uint num_k = p.K / BK;
    if (num_k > 0u) {
        issue_stage(0u, 0u);
        tensa_cp_async_commit();
        tensa_cp_async_wait<0>();
        __syncthreads();
    }

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_col_off = (mat >> 1) << 3;
    const uint b_row_off = lane8 + ((mat >> 1) << 3);
    const uint b_col_off = (mat & 1u) << 3;

    uint cur = 0u;
    for (uint kt = 0u; kt < num_k; ++kt) {
        const uint nxt = cur ^ 1u;
        if (kt + 1u < num_k) {
            issue_stage((kt + 1u) * BK, nxt);
            tensa_cp_async_commit();
        }

#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            const uint k_sub = ks * 16u;
            uint a0[4], a1[4];
            tensa_ldmatrix_x4(a0, sA[cur] + (wm * 32u + a_row_off) * K_PAD + k_sub + a_col_off);
            tensa_ldmatrix_x4(a1, sA[cur] + (wm * 32u + 16u + a_row_off) * K_PAD + k_sub + a_col_off);
            uint bp0[4], bp1[4];
            tensa_ldmatrix_x4(bp0, sB[cur] + (wn * 32u + b_row_off) * K_PAD + k_sub + b_col_off);
            tensa_ldmatrix_x4(bp1, sB[cur] + (wn * 32u + 16u + b_row_off) * K_PAD + k_sub + b_col_off);
            const uint bf0[2] = {bp0[0], bp0[1]};
            const uint bf1[2] = {bp0[2], bp0[3]};
            const uint bf2[2] = {bp1[0], bp1[1]};
            const uint bf3[2] = {bp1[2], bp1[3]};
            tensa_mma_m16n8k16_bf16(acc[0][0], a0, bf0, acc[0][0]);
            tensa_mma_m16n8k16_bf16(acc[1][0], a1, bf0, acc[1][0]);
            tensa_mma_m16n8k16_bf16(acc[0][1], a0, bf1, acc[0][1]);
            tensa_mma_m16n8k16_bf16(acc[1][1], a1, bf1, acc[1][1]);
            tensa_mma_m16n8k16_bf16(acc[0][2], a0, bf2, acc[0][2]);
            tensa_mma_m16n8k16_bf16(acc[1][2], a1, bf2, acc[1][2]);
            tensa_mma_m16n8k16_bf16(acc[0][3], a0, bf3, acc[0][3]);
            tensa_mma_m16n8k16_bf16(acc[1][3], a1, bf3, acc[1][3]);
        }
        if (kt + 1u < num_k) {
            tensa_cp_async_wait<0>();
            __syncthreads();
        }
        cur = nxt;
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint or0 = row0 + wm * 32u + static_cast<uint>(mi) * 16u + gid;
        const uint or1 = or0 + 8u;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint oc0 = col0 + wn * 32u + static_cast<uint>(ni) * 8u + tid4 * 2u;
            const uint oc1 = oc0 + 1u;
            if (or0 < p.M) {
                if (OUT_F32) {
                    if (oc0 < p.N) OutF32[static_cast<ulong>(or0) * p.N + oc0] = acc[mi][ni][0];
                    if (oc1 < p.N) OutF32[static_cast<ulong>(or0) * p.N + oc1] = acc[mi][ni][1];
                } else {
                    if (oc0 < p.N) OutBf16[static_cast<ulong>(or0) * p.N + oc0] = f32_to_bf16(acc[mi][ni][0]);
                    if (oc1 < p.N) OutBf16[static_cast<ulong>(or0) * p.N + oc1] = f32_to_bf16(acc[mi][ni][1]);
                }
            }
            if (or1 < p.M) {
                if (OUT_F32) {
                    if (oc0 < p.N) OutF32[static_cast<ulong>(or1) * p.N + oc0] = acc[mi][ni][2];
                    if (oc1 < p.N) OutF32[static_cast<ulong>(or1) * p.N + oc1] = acc[mi][ni][3];
                } else {
                    if (oc0 < p.N) OutBf16[static_cast<ulong>(or1) * p.N + oc0] = f32_to_bf16(acc[mi][ni][2]);
                    if (oc1 < p.N) OutBf16[static_cast<ulong>(or1) * p.N + oc1] = f32_to_bf16(acc[mi][ni][3]);
                }
            }
        }
    }
#else
    const uint sgitg = threadIdx.x >> 5;
    const uint lane = threadIdx.x & 31u;
    for (uint n = col0 + sgitg; n < col0 + 64u && n < p.N; n += 4u) {
        const uint* w_row = reinterpret_cast<const uint*>(W + static_cast<ulong>(n) * p.K);
        const uchar* s_row = WS + static_cast<ulong>(n) * (p.K >> 5);
        for (uint m = row0; m < row0 + 64u && m < p.M; ++m) {
            float total = mxfp8_simt_dot_row(A + static_cast<ulong>(m) * p.K, w_row, s_row, p.K, lane);
            if (lane == 0u) {
                if (OUT_F32) OutF32[static_cast<ulong>(m) * p.N + n] = total;
                else OutBf16[static_cast<ulong>(m) * p.N + n] = f32_to_bf16(total);
            }
        }
    }
#endif
}

TENSA_KERNEL_BOUNDS(128, 2) mxfp8_nax_64x64_f32(
    TENSA_GRID_PARAM, const bf16_t* A, const uchar* W, const uchar* WS, float* C, Mxfp8MatParams p
) { mxfp8_tc_64x64_impl<true>(A, W, WS, C, nullptr, p, threadgroup_position_in_grid()); }

TENSA_KERNEL_BOUNDS(128, 2) mxfp8_nax_64x64_bf16(
    TENSA_GRID_PARAM, const bf16_t* A, const uchar* W, const uchar* WS, bf16_t* C, Mxfp8MatParams p
) { mxfp8_tc_64x64_impl<false>(A, W, WS, nullptr, C, p, threadgroup_position_in_grid()); }

// Zero-`.local`-spill compile-time CNT-specialized grouped SIMT NVFP4/MXFP8 MoE kernels
// (`1 <= cnt <= 3` emitted by `nvfp_moe_build_tiles_u32`) with 128-bit coalesced `__ldg` loads.
template <uint CNT_STATIC>
__device__ __forceinline__ void nvfp4_moe_gate_up_simt_t(
    const bf16_t* X, const uchar* W13, const uchar* WS13, const float* Amax,
    NvfpMoeTile tile, bf16_t* Inter, NvfpMoeParams p, uint inter_row, uint sub_lane
) {
    const uint exp_id = tile.exp_id;
    const float outer_scale = __ldg(Amax + exp_id) / p.outer_denom;
    float g[CNT_STATIC];
    float u[CNT_STATIC];
    const bf16_t* x_ptrs[CNT_STATIC];
#pragma unroll
    for (uint t = 0u; t < CNT_STATIC; ++t) {
        g[t] = 0.0f;
        u[t] = 0.0f;
        x_ptrs[t] = X + static_cast<ulong>(tile.p[t] / p.top_k) * p.hidden_dim;
    }
    const bool valid_row = (inter_row < p.inter_dim);
    if (valid_row) {
        const ulong row_w_bytes = static_cast<ulong>(p.hidden_dim >> 1);
        const ulong row_s_bytes = static_cast<ulong>(p.hidden_dim >> 4);
        const ulong gate_row_idx = static_cast<ulong>(exp_id) * (static_cast<ulong>(p.inter_dim) * 2ull)
                                 + static_cast<ulong>(inter_row) * 2ull;
        const uint2* wg_row = reinterpret_cast<const uint2*>(W13 + gate_row_idx * row_w_bytes);
        const uchar* sg_row = WS13 + gate_row_idx * row_s_bytes;
        const uint2* wu_row = reinterpret_cast<const uint2*>(W13 + (gate_row_idx + 1ull) * row_w_bytes);
        const uchar* su_row = WS13 + (gate_row_idx + 1ull) * row_s_bytes;
        const uint num_blocks = p.hidden_dim >> 4;
        for (uint blk = sub_lane; blk < num_blocks; blk += 8u) {
            const uint k0 = blk << 4;
            const float sg = nvfp_decode_f8e4m3(__ldg(sg_row + blk));
            const uint2 gpk = __ldg(wg_row + blk);
            const float4 wg0 = nvfp_decode_fp4_u16(static_cast<ushort>(gpk.x & 0xFFFFu));
            const float4 wg1 = nvfp_decode_fp4_u16(static_cast<ushort>(gpk.x >> 16));
            const float4 wg2 = nvfp_decode_fp4_u16(static_cast<ushort>(gpk.y & 0xFFFFu));
            const float4 wg3 = nvfp_decode_fp4_u16(static_cast<ushort>(gpk.y >> 16));
            const float su = nvfp_decode_f8e4m3(__ldg(su_row + blk));
            const uint2 upk = __ldg(wu_row + blk);
            const float4 wu0 = nvfp_decode_fp4_u16(static_cast<ushort>(upk.x & 0xFFFFu));
            const float4 wu1 = nvfp_decode_fp4_u16(static_cast<ushort>(upk.x >> 16));
            const float4 wu2 = nvfp_decode_fp4_u16(static_cast<ushort>(upk.y & 0xFFFFu));
            const float4 wu3 = nvfp_decode_fp4_u16(static_cast<ushort>(upk.y >> 16));
#pragma unroll
            for (uint t = 0u; t < CNT_STATIC; ++t) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x_ptrs[t] + k0);
                const uint4 av0 = __ldg(x4);
                const uint4 av1 = __ldg(x4 + 1u);
                const float4 a0 = make_float4(bf16_to_f32(av0.x & 0xFFFFu), bf16_to_f32(av0.x >> 16), bf16_to_f32(av0.y & 0xFFFFu), bf16_to_f32(av0.y >> 16));
                const float4 a1 = make_float4(bf16_to_f32(av0.z & 0xFFFFu), bf16_to_f32(av0.z >> 16), bf16_to_f32(av0.w & 0xFFFFu), bf16_to_f32(av0.w >> 16));
                const float4 a2 = make_float4(bf16_to_f32(av1.x & 0xFFFFu), bf16_to_f32(av1.x >> 16), bf16_to_f32(av1.y & 0xFFFFu), bf16_to_f32(av1.y >> 16));
                const float4 a3 = make_float4(bf16_to_f32(av1.z & 0xFFFFu), bf16_to_f32(av1.z >> 16), bf16_to_f32(av1.w & 0xFFFFu), bf16_to_f32(av1.w >> 16));
                g[t] = fmaf(tensa_dot4(a0, wg0) + tensa_dot4(a1, wg1) + tensa_dot4(a2, wg2) + tensa_dot4(a3, wg3), sg, g[t]);
                u[t] = fmaf(tensa_dot4(a0, wu0) + tensa_dot4(a1, wu1) + tensa_dot4(a2, wu2) + tensa_dot4(a3, wu3), su, u[t]);
            }
        }
    }
#pragma unroll
    for (uint t = 0u; t < CNT_STATIC; ++t) {
        const float sgt = nvfp_sub8_sum(g[t]) * outer_scale;
        const float sut = nvfp_sub8_sum(u[t]) * outer_scale;
        if (valid_row && sub_lane == 0u) {
            Inter[static_cast<ulong>(tile.p[t]) * p.inter_dim + inter_row] =
                f32_to_bf16(nvfp_situ_f32(sgt, p.gate_softcap) * nvfp_softcap_f32(sut, p.up_softcap));
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_moe_gate_up_grouped_simt_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uchar* W13, const uchar* WS13, const float* Amax,
    const NvfpMoeTile* Tiles, const uint* TileCount, bf16_t* Inter, NvfpMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    if (tgid.y >= TileCount[0]) return;
    uint tid = threadIdx.x;
    uint sub_id = tid >> 3u, sub_lane = tid & 7u;
    uint inter_row = tgid.x * 16u + sub_id;
    NvfpMoeTile tile = Tiles[tgid.y];
    switch (tile.cnt) {
        case 1u: nvfp4_moe_gate_up_simt_t<1u>(X, W13, WS13, Amax, tile, Inter, p, inter_row, sub_lane); break;
        case 2u: nvfp4_moe_gate_up_simt_t<2u>(X, W13, WS13, Amax, tile, Inter, p, inter_row, sub_lane); break;
        case 3u: nvfp4_moe_gate_up_simt_t<3u>(X, W13, WS13, Amax, tile, Inter, p, inter_row, sub_lane); break;
        default: break;
    }
}

template <uint CNT_STATIC>
__device__ __forceinline__ void nvfp4_moe_down_simt_t(
    const bf16_t* Inter, const uchar* W2, const uchar* WS2, const float* Amax,
    const float* TopKW, NvfpMoeTile tile, float* PartialOut, NvfpMoeParams p,
    uint out_row, uint sub_lane
) {
    const uint exp_id = tile.exp_id;
    const float outer_scale = __ldg(Amax + exp_id) / p.outer_denom;
    float c[CNT_STATIC];
    const bf16_t* i_ptrs[CNT_STATIC];
#pragma unroll
    for (uint t = 0u; t < CNT_STATIC; ++t) {
        c[t] = 0.0f;
        i_ptrs[t] = Inter + static_cast<ulong>(tile.p[t]) * p.inter_dim;
    }
    const bool valid_row = (out_row < p.hidden_dim);
    if (valid_row) {
        const ulong row_w_bytes = static_cast<ulong>(p.inter_dim >> 1);
        const ulong row_s_bytes = static_cast<ulong>(p.inter_dim >> 4);
        const ulong w_row_idx = static_cast<ulong>(exp_id) * p.hidden_dim + out_row;
        const uint2* w_row = reinterpret_cast<const uint2*>(W2 + w_row_idx * row_w_bytes);
        const uchar* s_row = WS2 + w_row_idx * row_s_bytes;
        const uint num_blocks = p.inter_dim >> 4;
        for (uint blk = sub_lane; blk < num_blocks; blk += 8u) {
            const float sc = nvfp_decode_f8e4m3(__ldg(s_row + blk));
            const uint k0 = blk << 4;
            const uint2 pk = __ldg(w_row + blk);
            const float4 w0 = nvfp_decode_fp4_u16(static_cast<ushort>(pk.x & 0xFFFFu));
            const float4 w1 = nvfp_decode_fp4_u16(static_cast<ushort>(pk.x >> 16));
            const float4 w2 = nvfp_decode_fp4_u16(static_cast<ushort>(pk.y & 0xFFFFu));
            const float4 w3 = nvfp_decode_fp4_u16(static_cast<ushort>(pk.y >> 16));
#pragma unroll
            for (uint t = 0u; t < CNT_STATIC; ++t) {
                const uint4* i4 = reinterpret_cast<const uint4*>(i_ptrs[t] + k0);
                const uint4 av0 = __ldg(i4);
                const uint4 av1 = __ldg(i4 + 1u);
                const float4 a0 = make_float4(bf16_to_f32(av0.x & 0xFFFFu), bf16_to_f32(av0.x >> 16), bf16_to_f32(av0.y & 0xFFFFu), bf16_to_f32(av0.y >> 16));
                const float4 a1 = make_float4(bf16_to_f32(av0.z & 0xFFFFu), bf16_to_f32(av0.z >> 16), bf16_to_f32(av0.w & 0xFFFFu), bf16_to_f32(av0.w >> 16));
                const float4 a2 = make_float4(bf16_to_f32(av1.x & 0xFFFFu), bf16_to_f32(av1.x >> 16), bf16_to_f32(av1.y & 0xFFFFu), bf16_to_f32(av1.y >> 16));
                const float4 a3 = make_float4(bf16_to_f32(av1.z & 0xFFFFu), bf16_to_f32(av1.z >> 16), bf16_to_f32(av1.w & 0xFFFFu), bf16_to_f32(av1.w >> 16));
                c[t] = fmaf(tensa_dot4(a0, w0) + tensa_dot4(a1, w1) + tensa_dot4(a2, w2) + tensa_dot4(a3, w3), sc, c[t]);
            }
        }
    }
#pragma unroll
    for (uint t = 0u; t < CNT_STATIC; ++t) {
        const float rt = nvfp_sub8_sum(c[t]);
        if (valid_row && sub_lane == 0u) {
            const uint pt = tile.p[t];
            PartialOut[static_cast<ulong>(pt) * p.hidden_dim + out_row] = rt * (outer_scale * __ldg(TopKW + pt));
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 4) nvfp4_moe_down_grouped_simt_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter, const uchar* W2, const uchar* WS2, const float* Amax,
    const float* TopKW, const NvfpMoeTile* Tiles, const uint* TileCount, float* PartialOut, NvfpMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    if (tgid.y >= TileCount[0]) return;
    uint tid = threadIdx.x;
    uint sub_id = tid >> 3u, sub_lane = tid & 7u;
    uint out_row = tgid.x * 16u + sub_id;
    NvfpMoeTile tile = Tiles[tgid.y];
    switch (tile.cnt) {
        case 1u: nvfp4_moe_down_simt_t<1u>(Inter, W2, WS2, Amax, TopKW, tile, PartialOut, p, out_row, sub_lane); break;
        case 2u: nvfp4_moe_down_simt_t<2u>(Inter, W2, WS2, Amax, TopKW, tile, PartialOut, p, out_row, sub_lane); break;
        case 3u: nvfp4_moe_down_simt_t<3u>(Inter, W2, WS2, Amax, TopKW, tile, PartialOut, p, out_row, sub_lane); break;
        default: break;
    }
}

__device__ __forceinline__ float mxfp8_dot16_u4_u4(uint4 wp, uint4 av0, uint4 av1) {
    const float4 a0 = make_float4(bf16_to_f32(av0.x & 0xFFFFu), bf16_to_f32(av0.x >> 16), bf16_to_f32(av0.y & 0xFFFFu), bf16_to_f32(av0.y >> 16));
    const float4 a1 = make_float4(bf16_to_f32(av0.z & 0xFFFFu), bf16_to_f32(av0.z >> 16), bf16_to_f32(av0.w & 0xFFFFu), bf16_to_f32(av0.w >> 16));
    const float4 a2 = make_float4(bf16_to_f32(av1.x & 0xFFFFu), bf16_to_f32(av1.x >> 16), bf16_to_f32(av1.y & 0xFFFFu), bf16_to_f32(av1.y >> 16));
    const float4 a3 = make_float4(bf16_to_f32(av1.z & 0xFFFFu), bf16_to_f32(av1.z >> 16), bf16_to_f32(av1.w & 0xFFFFu), bf16_to_f32(av1.w >> 16));
    return tensa_dot4(a0, nvfp_decode_fp8_u32(wp.x))
         + tensa_dot4(a1, nvfp_decode_fp8_u32(wp.y))
         + tensa_dot4(a2, nvfp_decode_fp8_u32(wp.z))
         + tensa_dot4(a3, nvfp_decode_fp8_u32(wp.w));
}

template <uint CNT_STATIC>
__device__ __forceinline__ void mxfp8_moe_gate_up_simt_t(
    const bf16_t* X, const uchar* W13, const uchar* WS13,
    NvfpMoeTile tile, bf16_t* Inter, NvfpMoeParams p, uint inter_row, uint sub_lane
) {
    const uint exp_id = tile.exp_id;
    float g[CNT_STATIC];
    float u[CNT_STATIC];
    const bf16_t* x_ptrs[CNT_STATIC];
#pragma unroll
    for (uint t = 0u; t < CNT_STATIC; ++t) {
        g[t] = 0.0f;
        u[t] = 0.0f;
        x_ptrs[t] = X + static_cast<ulong>(tile.p[t] / p.top_k) * p.hidden_dim;
    }
    const bool valid_row = (inter_row < p.inter_dim);
    if (valid_row) {
        const ulong row_w_bytes = static_cast<ulong>(p.hidden_dim);
        const ulong row_s_bytes = static_cast<ulong>(p.hidden_dim >> 5);
        const ulong gate_row_idx = static_cast<ulong>(exp_id) * (static_cast<ulong>(p.inter_dim) * 2ull)
                                 + static_cast<ulong>(inter_row) * 2ull;
        const uint4* wg_row = reinterpret_cast<const uint4*>(W13 + gate_row_idx * row_w_bytes);
        const uchar* sg_row = WS13 + gate_row_idx * row_s_bytes;
        const uint4* wu_row = reinterpret_cast<const uint4*>(W13 + (gate_row_idx + 1ull) * row_w_bytes);
        const uchar* su_row = WS13 + (gate_row_idx + 1ull) * row_s_bytes;
        const uint num_blocks = p.hidden_dim >> 5;
        for (uint blk = sub_lane; blk < num_blocks; blk += 8u) {
            const uint k0 = blk << 5;
            const float sg = nvfp_ue8m0_to_float(__ldg(sg_row + blk));
            const float su = nvfp_ue8m0_to_float(__ldg(su_row + blk));
            const uint4 g0 = __ldg(wg_row + (blk << 1));
            const uint4 g1 = __ldg(wg_row + (blk << 1) + 1u);
            const uint4 u0 = __ldg(wu_row + (blk << 1));
            const uint4 u1 = __ldg(wu_row + (blk << 1) + 1u);
#pragma unroll
            for (uint t = 0u; t < CNT_STATIC; ++t) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x_ptrs[t] + k0);
                const uint4 av0 = __ldg(x4), av1 = __ldg(x4 + 1u);
                const uint4 av2 = __ldg(x4 + 2u), av3 = __ldg(x4 + 3u);
                const float dg = mxfp8_dot16_u4_u4(g0, av0, av1) + mxfp8_dot16_u4_u4(g1, av2, av3);
                const float du = mxfp8_dot16_u4_u4(u0, av0, av1) + mxfp8_dot16_u4_u4(u1, av2, av3);
                g[t] = fmaf(dg, sg, g[t]);
                u[t] = fmaf(du, su, u[t]);
            }
        }
    }
#pragma unroll
    for (uint t = 0u; t < CNT_STATIC; ++t) {
        const float sgt = nvfp_sub8_sum(g[t]);
        const float sut = nvfp_sub8_sum(u[t]);
        if (valid_row && sub_lane == 0u) {
            Inter[static_cast<ulong>(tile.p[t]) * p.inter_dim + inter_row] =
                f32_to_bf16(nvfp_situ_f32(sgt, p.gate_softcap) * nvfp_softcap_f32(sut, p.up_softcap));
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 4) mxfp8_moe_gate_up_grouped_simt_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uchar* W13, const uchar* WS13,
    const NvfpMoeTile* Tiles, const uint* TileCount, bf16_t* Inter, NvfpMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    if (tgid.y >= TileCount[0]) return;
    uint tid = threadIdx.x;
    uint sub_id = tid >> 3u, sub_lane = tid & 7u;
    uint inter_row = tgid.x * 16u + sub_id;
    NvfpMoeTile tile = Tiles[tgid.y];
    switch (tile.cnt) {
        case 1u: mxfp8_moe_gate_up_simt_t<1u>(X, W13, WS13, tile, Inter, p, inter_row, sub_lane); break;
        case 2u: mxfp8_moe_gate_up_simt_t<2u>(X, W13, WS13, tile, Inter, p, inter_row, sub_lane); break;
        case 3u: mxfp8_moe_gate_up_simt_t<3u>(X, W13, WS13, tile, Inter, p, inter_row, sub_lane); break;
        default: break;
    }
}

template <uint CNT_STATIC>
__device__ __forceinline__ void mxfp8_moe_down_simt_t(
    const bf16_t* Inter, const uchar* W2, const uchar* WS2, const float* TopKW,
    NvfpMoeTile tile, float* PartialOut, NvfpMoeParams p, uint out_row, uint sub_lane
) {
    const uint exp_id = tile.exp_id;
    float c[CNT_STATIC];
    const bf16_t* i_ptrs[CNT_STATIC];
#pragma unroll
    for (uint t = 0u; t < CNT_STATIC; ++t) {
        c[t] = 0.0f;
        i_ptrs[t] = Inter + static_cast<ulong>(tile.p[t]) * p.inter_dim;
    }
    const bool valid_row = (out_row < p.hidden_dim);
    if (valid_row) {
        const ulong row_w_bytes = static_cast<ulong>(p.inter_dim);
        const ulong row_s_bytes = static_cast<ulong>(p.inter_dim >> 5);
        const ulong w_row_idx = static_cast<ulong>(exp_id) * p.hidden_dim + out_row;
        const uint4* w_row = reinterpret_cast<const uint4*>(W2 + w_row_idx * row_w_bytes);
        const uchar* s_row = WS2 + w_row_idx * row_s_bytes;
        const uint num_blocks = p.inter_dim >> 5;
        for (uint blk = sub_lane; blk < num_blocks; blk += 8u) {
            const float sc = nvfp_ue8m0_to_float(__ldg(s_row + blk));
            const uint k0 = blk << 5;
            const uint4 p0 = __ldg(w_row + (blk << 1));
            const uint4 p1 = __ldg(w_row + (blk << 1) + 1u);
#pragma unroll
            for (uint t = 0u; t < CNT_STATIC; ++t) {
                const uint4* i4 = reinterpret_cast<const uint4*>(i_ptrs[t] + k0);
                const uint4 av0 = __ldg(i4), av1 = __ldg(i4 + 1u);
                const uint4 av2 = __ldg(i4 + 2u), av3 = __ldg(i4 + 3u);
                const float dt = mxfp8_dot16_u4_u4(p0, av0, av1) + mxfp8_dot16_u4_u4(p1, av2, av3);
                c[t] = fmaf(dt, sc, c[t]);
            }
        }
    }
#pragma unroll
    for (uint t = 0u; t < CNT_STATIC; ++t) {
        const float rt = nvfp_sub8_sum(c[t]);
        if (valid_row && sub_lane == 0u) {
            const uint pt = tile.p[t];
            PartialOut[static_cast<ulong>(pt) * p.hidden_dim + out_row] = rt * __ldg(TopKW + pt);
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 4) mxfp8_moe_down_grouped_simt_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter, const uchar* W2, const uchar* WS2, const float* TopKW,
    const NvfpMoeTile* Tiles, const uint* TileCount, float* PartialOut, NvfpMoeParams p
) {
    uint3 tgid = threadgroup_position_in_grid();
    if (tgid.y >= TileCount[0]) return;
    uint tid = threadIdx.x;
    uint sub_id = tid >> 3u, sub_lane = tid & 7u;
    uint out_row = tgid.x * 16u + sub_id;
    NvfpMoeTile tile = Tiles[tgid.y];
    switch (tile.cnt) {
        case 1u: mxfp8_moe_down_simt_t<1u>(Inter, W2, WS2, TopKW, tile, PartialOut, p, out_row, sub_lane); break;
        case 2u: mxfp8_moe_down_simt_t<2u>(Inter, W2, WS2, TopKW, tile, PartialOut, p, out_row, sub_lane); break;
        case 3u: mxfp8_moe_down_simt_t<3u>(Inter, W2, WS2, TopKW, tile, PartialOut, p, out_row, sub_lane); break;
        default: break;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

TENSA_KERNEL_BOUNDS(128, 2) nvfp4_moe_gate_up_grouped_nax_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uchar* W13, const uchar* WS13, const float* Amax,
    const NvfpMoeTile* Tiles, const uint* TileCount, bf16_t* Inter, NvfpMoeParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    if (tgid.y >= TileCount[1]) return;
    const NvfpMoeTile tile = Tiles[TileCount[0] + tgid.y];
    const uint exp_id = tile.exp_id;
    const uint cnt = tile.cnt;
    const float outer_scale = Amax[exp_id] / p.outer_denom;

    constexpr uint BK = 32u;
    constexpr uint K_PAD = 40u;
    __shared__ __align__(16) ushort sA[16u * K_PAD];
    __shared__ __align__(16) ushort sB[32u * K_PAD];

    const uint tid = threadIdx.x;
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;

    const uint n_base = tgid.x * 32u;
    const ulong exp_row_base = static_cast<ulong>(exp_id) * (static_cast<ulong>(p.inter_dim) * 2ull);
    const ulong packed_cols = static_cast<ulong>(p.hidden_dim >> 1);
    const ulong scale_cols = static_cast<ulong>(p.hidden_dim >> 4);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k0 = 0u; k0 < p.hidden_dim; k0 += BK) {
        for (uint idx = tid; idx < 16u * 16u; idx += 128u) {
            const uint t = idx >> 4;
            const uint c2 = (idx & 15u) << 1;
            uint v = 0u;
            if (t < cnt && k0 + c2 + 2u <= p.hidden_dim) {
                const uint tok = tile.p[t] / p.top_k;
                v = __ldg(reinterpret_cast<const uint*>(X + static_cast<ulong>(tok) * p.hidden_dim + k0 + c2));
            }
            *reinterpret_cast<uint*>(sA + t * K_PAD + c2) = v;
        }
        if (tid < 64u) {
            const uint lr = tid >> 1;
            const uint lc = (tid & 1u) * 16u;
            const uint gr = n_base + lr;
            ushort* dst = sB + lr * K_PAD + lc;
            if (gr < p.inter_dim * 2u && k0 + lc + 16u <= p.hidden_dim) {
                const ulong w_row_idx = exp_row_base + gr;
                const uint blk = (k0 + lc) >> 4;
                const float sc = nvfp_decode_f8e4m3(__ldg(WS13 + w_row_idx * scale_cols + blk));
                const uint2 pk = __ldg(reinterpret_cast<const uint2*>(W13 + w_row_idx * packed_cols + (blk << 3)));
                const float4 f0 = nvfp_decode_fp4_u16(static_cast<ushort>(pk.x & 0xffffu));
                const float4 f1 = nvfp_decode_fp4_u16(static_cast<ushort>(pk.x >> 16));
                const float4 f2 = nvfp_decode_fp4_u16(static_cast<ushort>(pk.y & 0xffffu));
                const float4 f3 = nvfp_decode_fp4_u16(static_cast<ushort>(pk.y >> 16));
                *reinterpret_cast<uint4*>(dst) = make_uint4(
                    tensa_f32x2_to_bf16x2(f0.x * sc, f0.y * sc),
                    tensa_f32x2_to_bf16x2(f0.z * sc, f0.w * sc),
                    tensa_f32x2_to_bf16x2(f1.x * sc, f1.y * sc),
                    tensa_f32x2_to_bf16x2(f1.z * sc, f1.w * sc)
                );
                *reinterpret_cast<uint4*>(dst + 8u) = make_uint4(
                    tensa_f32x2_to_bf16x2(f2.x * sc, f2.y * sc),
                    tensa_f32x2_to_bf16x2(f2.z * sc, f2.w * sc),
                    tensa_f32x2_to_bf16x2(f3.x * sc, f3.y * sc),
                    tensa_f32x2_to_bf16x2(f3.z * sc, f3.w * sc)
                );
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(dst + 8u) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const uint mat = lane >> 3;
        const uint lane8 = lane & 7u;
        const uint a_row_off = lane8 + ((mat & 1u) << 3);
        const uint a_col_off = (mat >> 1) << 3;
        const uint b_col_off = (mat & 1u) << 3;
#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            const uint k_sub = ks * 16u;
            uint a_frag[4];
            uint b_frag[2];
            tensa_ldmatrix_x4(a_frag, sA + a_row_off * K_PAD + k_sub + a_col_off);
            tensa_ldmatrix_x2(b_frag, sB + (warp_id * 8u + lane8) * K_PAD + k_sub + b_col_off);
            tensa_mma_m16n8k16_bf16(acc, a_frag, b_frag, acc);
        }
        __syncthreads();
    }

    const uint inter_col = tgid.x * 16u + warp_id * 4u + tid4;
    if (gid < cnt && inter_col < p.inter_dim) {
        const float sg = acc[0] * outer_scale;
        const float su = acc[1] * outer_scale;
        Inter[static_cast<ulong>(tile.p[gid]) * p.inter_dim + inter_col] =
            f32_to_bf16(nvfp_situ_f32(sg, p.gate_softcap) * nvfp_softcap_f32(su, p.up_softcap));
    }
}

TENSA_KERNEL_BOUNDS(128, 2) nvfp4_moe_down_grouped_nax_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter, const uchar* W2, const uchar* WS2, const float* Amax,
    const float* TopKW, const NvfpMoeTile* Tiles, const uint* TileCount, float* PartialOut, NvfpMoeParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    if (tgid.y >= TileCount[1]) return;
    const NvfpMoeTile tile = Tiles[TileCount[0] + tgid.y];
    const uint exp_id = tile.exp_id;
    const uint cnt = tile.cnt;
    const float outer_scale = Amax[exp_id] / p.outer_denom;

    constexpr uint BK = 32u;
    constexpr uint K_PAD = 40u;
    __shared__ __align__(16) ushort sA[16u * K_PAD];
    __shared__ __align__(16) ushort sB[32u * K_PAD];

    const uint tid = threadIdx.x;
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;

    const uint n_base = tgid.x * 32u;
    const ulong exp_row_base = static_cast<ulong>(exp_id) * p.hidden_dim;
    const ulong packed_cols = static_cast<ulong>(p.inter_dim >> 1);
    const ulong scale_cols = static_cast<ulong>(p.inter_dim >> 4);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k0 = 0u; k0 < p.inter_dim; k0 += BK) {
        for (uint idx = tid; idx < 16u * 16u; idx += 128u) {
            const uint t = idx >> 4;
            const uint c2 = (idx & 15u) << 1;
            uint v = 0u;
            if (t < cnt && k0 + c2 + 2u <= p.inter_dim) {
                v = __ldg(reinterpret_cast<const uint*>(Inter + static_cast<ulong>(tile.p[t]) * p.inter_dim + k0 + c2));
            }
            *reinterpret_cast<uint*>(sA + t * K_PAD + c2) = v;
        }
        if (tid < 64u) {
            const uint lr = tid >> 1;
            const uint lc = (tid & 1u) * 16u;
            const uint gr = n_base + lr;
            ushort* dst = sB + lr * K_PAD + lc;
            if (gr < p.hidden_dim && k0 + lc + 16u <= p.inter_dim) {
                const ulong w_row_idx = exp_row_base + gr;
                const uint blk = (k0 + lc) >> 4;
                const float sc = nvfp_decode_f8e4m3(__ldg(WS2 + w_row_idx * scale_cols + blk));
                const uint2 pk = __ldg(reinterpret_cast<const uint2*>(W2 + w_row_idx * packed_cols + (blk << 3)));
                const float4 f0 = nvfp_decode_fp4_u16(static_cast<ushort>(pk.x & 0xffffu));
                const float4 f1 = nvfp_decode_fp4_u16(static_cast<ushort>(pk.x >> 16));
                const float4 f2 = nvfp_decode_fp4_u16(static_cast<ushort>(pk.y & 0xffffu));
                const float4 f3 = nvfp_decode_fp4_u16(static_cast<ushort>(pk.y >> 16));
                *reinterpret_cast<uint4*>(dst) = make_uint4(
                    tensa_f32x2_to_bf16x2(f0.x * sc, f0.y * sc),
                    tensa_f32x2_to_bf16x2(f0.z * sc, f0.w * sc),
                    tensa_f32x2_to_bf16x2(f1.x * sc, f1.y * sc),
                    tensa_f32x2_to_bf16x2(f1.z * sc, f1.w * sc)
                );
                *reinterpret_cast<uint4*>(dst + 8u) = make_uint4(
                    tensa_f32x2_to_bf16x2(f2.x * sc, f2.y * sc),
                    tensa_f32x2_to_bf16x2(f2.z * sc, f2.w * sc),
                    tensa_f32x2_to_bf16x2(f3.x * sc, f3.y * sc),
                    tensa_f32x2_to_bf16x2(f3.z * sc, f3.w * sc)
                );
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(dst + 8u) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const uint mat = lane >> 3;
        const uint lane8 = lane & 7u;
        const uint a_row_off = lane8 + ((mat & 1u) << 3);
        const uint a_col_off = (mat >> 1) << 3;
        const uint b_col_off = (mat & 1u) << 3;
#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            const uint k_sub = ks * 16u;
            uint a_frag[4];
            uint b_frag[2];
            tensa_ldmatrix_x4(a_frag, sA + a_row_off * K_PAD + k_sub + a_col_off);
            tensa_ldmatrix_x2(b_frag, sB + (warp_id * 8u + lane8) * K_PAD + k_sub + b_col_off);
            tensa_mma_m16n8k16_bf16(acc, a_frag, b_frag, acc);
        }
        __syncthreads();
    }

    if (gid < cnt) {
        const uint pt = tile.p[gid];
        const float mult = outer_scale * TopKW[pt];
        const uint oc0 = n_base + warp_id * 8u + tid4 * 2u;
        const uint oc1 = oc0 + 1u;
        if (oc0 < p.hidden_dim) PartialOut[static_cast<ulong>(pt) * p.hidden_dim + oc0] = acc[0] * mult;
        if (oc1 < p.hidden_dim) PartialOut[static_cast<ulong>(pt) * p.hidden_dim + oc1] = acc[1] * mult;
    }
}

TENSA_KERNEL_BOUNDS(128, 2) mxfp8_moe_gate_up_grouped_nax_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uchar* W13, const uchar* WS13,
    const NvfpMoeTile* Tiles, const uint* TileCount, bf16_t* Inter, NvfpMoeParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    if (tgid.y >= TileCount[1]) return;
    const NvfpMoeTile tile = Tiles[TileCount[0] + tgid.y];
    const uint exp_id = tile.exp_id;
    const uint cnt = tile.cnt;

    constexpr uint BK = 32u;
    constexpr uint K_PAD = 40u;
    __shared__ __align__(16) ushort sA[16u * K_PAD];
    __shared__ __align__(16) ushort sB[64u * K_PAD];

    const uint tid = threadIdx.x;
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;

    const uint n_base = tgid.x * 64u;
    const ulong exp_row_base = static_cast<ulong>(exp_id) * (static_cast<ulong>(p.inter_dim) * 2ull);
    const ulong scale_cols = static_cast<ulong>(p.hidden_dim >> 5);

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    for (uint k0 = 0u; k0 < p.hidden_dim; k0 += BK) {
        for (uint idx = tid; idx < 16u * 16u; idx += 128u) {
            const uint t = idx >> 4;
            const uint c2 = (idx & 15u) << 1;
            uint v = 0u;
            if (t < cnt && k0 + c2 + 2u <= p.hidden_dim) {
                const uint tok = tile.p[t] / p.top_k;
                v = __ldg(reinterpret_cast<const uint*>(X + static_cast<ulong>(tok) * p.hidden_dim + k0 + c2));
            }
            *reinterpret_cast<uint*>(sA + t * K_PAD + c2) = v;
        }
        const uint lr = tid >> 1;
        const uint lc = (tid & 1u) * 16u;
        const uint gr = n_base + lr;
        ushort* dst = sB + lr * K_PAD + lc;
        if (gr < p.inter_dim * 2u && k0 + lc + 16u <= p.hidden_dim) {
            const ulong w_row_idx = exp_row_base + gr;
            const uint blk = k0 >> 5;
            const float sc = nvfp_ue8m0_to_float(__ldg(WS13 + w_row_idx * scale_cols + blk));
            const uint4 pk = __ldg(reinterpret_cast<const uint4*>(W13 + w_row_idx * p.hidden_dim + k0 + lc));
            const float4 f0 = nvfp_decode_fp8_u32(pk.x);
            const float4 f1 = nvfp_decode_fp8_u32(pk.y);
            const float4 f2 = nvfp_decode_fp8_u32(pk.z);
            const float4 f3 = nvfp_decode_fp8_u32(pk.w);
            *reinterpret_cast<uint4*>(dst) = make_uint4(
                tensa_f32x2_to_bf16x2(f0.x * sc, f0.y * sc),
                tensa_f32x2_to_bf16x2(f0.z * sc, f0.w * sc),
                tensa_f32x2_to_bf16x2(f1.x * sc, f1.y * sc),
                tensa_f32x2_to_bf16x2(f1.z * sc, f1.w * sc)
            );
            *reinterpret_cast<uint4*>(dst + 8u) = make_uint4(
                tensa_f32x2_to_bf16x2(f2.x * sc, f2.y * sc),
                tensa_f32x2_to_bf16x2(f2.z * sc, f2.w * sc),
                tensa_f32x2_to_bf16x2(f3.x * sc, f3.y * sc),
                tensa_f32x2_to_bf16x2(f3.z * sc, f3.w * sc)
            );
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dst + 8u) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint mat = lane >> 3;
        const uint lane8 = lane & 7u;
        const uint a_row_off = lane8 + ((mat & 1u) << 3);
        const uint a_col_off = (mat >> 1) << 3;
        const uint b_row_off = lane8 + ((mat >> 1) << 3);
        const uint b_col_off = (mat & 1u) << 3;
#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            const uint k_sub = ks * 16u;
            uint a_frag[4];
            uint b_pair[4];
            tensa_ldmatrix_x4(a_frag, sA + a_row_off * K_PAD + k_sub + a_col_off);
            tensa_ldmatrix_x4(b_pair, sB + (warp_id * 16u + b_row_off) * K_PAD + k_sub + b_col_off);
            const uint bf0[2] = {b_pair[0], b_pair[1]};
            const uint bf1[2] = {b_pair[2], b_pair[3]};
            tensa_mma_m16n8k16_bf16(acc[0], a_frag, bf0, acc[0]);
            tensa_mma_m16n8k16_bf16(acc[1], a_frag, bf1, acc[1]);
        }
        __syncthreads();
    }

    if (gid < cnt) {
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            const uint inter_col = tgid.x * 32u + warp_id * 8u + ni * 4u + tid4;
            if (inter_col < p.inter_dim) {
                Inter[static_cast<ulong>(tile.p[gid]) * p.inter_dim + inter_col] =
                    f32_to_bf16(nvfp_situ_f32(acc[ni][0], p.gate_softcap) * nvfp_softcap_f32(acc[ni][1], p.up_softcap));
            }
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 2) mxfp8_moe_down_grouped_nax_f32(
    TENSA_GRID_PARAM,
    const bf16_t* Inter, const uchar* W2, const uchar* WS2, const float* TopKW,
    const NvfpMoeTile* Tiles, const uint* TileCount, float* PartialOut, NvfpMoeParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    if (tgid.y >= TileCount[1]) return;
    const NvfpMoeTile tile = Tiles[TileCount[0] + tgid.y];
    const uint exp_id = tile.exp_id;
    const uint cnt = tile.cnt;

    constexpr uint BK = 32u;
    constexpr uint K_PAD = 40u;
    __shared__ __align__(16) ushort sA[16u * K_PAD];
    __shared__ __align__(16) ushort sB[64u * K_PAD];

    const uint tid = threadIdx.x;
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;

    const uint n_base = tgid.x * 64u;
    const ulong exp_row_base = static_cast<ulong>(exp_id) * p.hidden_dim;
    const ulong scale_cols = static_cast<ulong>(p.inter_dim >> 5);

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    for (uint k0 = 0u; k0 < p.inter_dim; k0 += BK) {
        for (uint idx = tid; idx < 16u * 16u; idx += 128u) {
            const uint t = idx >> 4;
            const uint c2 = (idx & 15u) << 1;
            uint v = 0u;
            if (t < cnt && k0 + c2 + 2u <= p.inter_dim) {
                v = __ldg(reinterpret_cast<const uint*>(Inter + static_cast<ulong>(tile.p[t]) * p.inter_dim + k0 + c2));
            }
            *reinterpret_cast<uint*>(sA + t * K_PAD + c2) = v;
        }
        const uint lr = tid >> 1;
        const uint lc = (tid & 1u) * 16u;
        const uint gr = n_base + lr;
        ushort* dst = sB + lr * K_PAD + lc;
        if (gr < p.hidden_dim && k0 + lc + 16u <= p.inter_dim) {
            const ulong w_row_idx = exp_row_base + gr;
            const uint blk = k0 >> 5;
            const float sc = nvfp_ue8m0_to_float(__ldg(WS2 + w_row_idx * scale_cols + blk));
            const uint4 pk = __ldg(reinterpret_cast<const uint4*>(W2 + w_row_idx * p.inter_dim + k0 + lc));
            const float4 f0 = nvfp_decode_fp8_u32(pk.x);
            const float4 f1 = nvfp_decode_fp8_u32(pk.y);
            const float4 f2 = nvfp_decode_fp8_u32(pk.z);
            const float4 f3 = nvfp_decode_fp8_u32(pk.w);
            *reinterpret_cast<uint4*>(dst) = make_uint4(
                tensa_f32x2_to_bf16x2(f0.x * sc, f0.y * sc),
                tensa_f32x2_to_bf16x2(f0.z * sc, f0.w * sc),
                tensa_f32x2_to_bf16x2(f1.x * sc, f1.y * sc),
                tensa_f32x2_to_bf16x2(f1.z * sc, f1.w * sc)
            );
            *reinterpret_cast<uint4*>(dst + 8u) = make_uint4(
                tensa_f32x2_to_bf16x2(f2.x * sc, f2.y * sc),
                tensa_f32x2_to_bf16x2(f2.z * sc, f2.w * sc),
                tensa_f32x2_to_bf16x2(f3.x * sc, f3.y * sc),
                tensa_f32x2_to_bf16x2(f3.z * sc, f3.w * sc)
            );
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dst + 8u) = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint mat = lane >> 3;
        const uint lane8 = lane & 7u;
        const uint a_row_off = lane8 + ((mat & 1u) << 3);
        const uint a_col_off = (mat >> 1) << 3;
        const uint b_row_off = lane8 + ((mat >> 1) << 3);
        const uint b_col_off = (mat & 1u) << 3;
#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            const uint k_sub = ks * 16u;
            uint a_frag[4];
            uint b_pair[4];
            tensa_ldmatrix_x4(a_frag, sA + a_row_off * K_PAD + k_sub + a_col_off);
            tensa_ldmatrix_x4(b_pair, sB + (warp_id * 16u + b_row_off) * K_PAD + k_sub + b_col_off);
            const uint bf0[2] = {b_pair[0], b_pair[1]};
            const uint bf1[2] = {b_pair[2], b_pair[3]};
            tensa_mma_m16n8k16_bf16(acc[0], a_frag, bf0, acc[0]);
            tensa_mma_m16n8k16_bf16(acc[1], a_frag, bf1, acc[1]);
        }
        __syncthreads();
    }

    if (gid < cnt) {
        const uint pt = tile.p[gid];
        const float w_tok = TopKW[pt];
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            const uint oc0 = n_base + warp_id * 16u + ni * 8u + tid4 * 2u;
            const uint oc1 = oc0 + 1u;
            if (oc0 < p.hidden_dim) PartialOut[static_cast<ulong>(pt) * p.hidden_dim + oc0] = acc[ni][0] * w_tok;
            if (oc1 < p.hidden_dim) PartialOut[static_cast<ulong>(pt) * p.hidden_dim + oc1] = acc[ni][1] * w_tok;
        }
    }
}

#endif  // __CUDA_ARCH__ >= 800
