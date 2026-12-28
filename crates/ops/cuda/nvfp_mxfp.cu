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

__device__ __constant__ float kNvfpFp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float nvfp_decode_fp4_nibble(uint nib) {
    return kNvfpFp4Lut[nib & 15u];
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ float nvfp_f16_bits_to_f32(ushort h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}
#endif

__device__ __forceinline__ float4 nvfp_decode_fp4_u16(ushort pk) {
#if defined(TENSA_CUDA_SM120A) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint h01, h23;
    asm(
        "{\n\t"
        " .reg .b8 b0, b1;\n\t"
        " mov.b16 {b0, b1}, %2;\n\t"
        " cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        " cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "}"
        : "=r"(h01), "=r"(h23)
        : "h"(pk)
    );
    return make_float4(
        nvfp_f16_bits_to_f32(static_cast<ushort>(h01 & 0xFFFFu)),
        nvfp_f16_bits_to_f32(static_cast<ushort>(h01 >> 16)),
        nvfp_f16_bits_to_f32(static_cast<ushort>(h23 & 0xFFFFu)),
        nvfp_f16_bits_to_f32(static_cast<ushort>(h23 >> 16))
    );
#else
    return make_float4(
        nvfp_decode_fp4_nibble(pk),
        nvfp_decode_fp4_nibble(pk >> 4),
        nvfp_decode_fp4_nibble(pk >> 8),
        nvfp_decode_fp4_nibble(pk >> 12)
    );
#endif
}

__device__ __forceinline__ float nvfp_decode_f8e4m3(uchar bits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint h01;
    ushort in_u16 = static_cast<ushort>(bits);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(in_u16));
    return nvfp_f16_bits_to_f32(static_cast<ushort>(h01 & 0xFFFFu));
#else
    uint sign = (static_cast<uint>(bits >> 7)) << 31;
    uint exp = (bits >> 3) & 0x0Fu;
    uint mant = bits & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) {
        return __uint_as_float(sign | 0x7FC00000u); // OCP quiet NaN
    }
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float v = static_cast<float>(mant) * (1.0f / 512.0f);
        return (sign != 0u) ? -v : v;
    }
    uint f32_exp = (exp + 120u) << 23;
    uint f32_mant = mant << 20;
    return __uint_as_float(sign | f32_exp | f32_mant);
#endif
}

__device__ __forceinline__ float4 nvfp_decode_fp8_u32(uint pk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint h01, h23;
    ushort lo = static_cast<ushort>(pk & 0xFFFFu);
    ushort hi = static_cast<ushort>(pk >> 16);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01) : "h"(lo));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h23) : "h"(hi));
    return make_float4(
        nvfp_f16_bits_to_f32(static_cast<ushort>(h01 & 0xFFFFu)),
        nvfp_f16_bits_to_f32(static_cast<ushort>(h01 >> 16)),
        nvfp_f16_bits_to_f32(static_cast<ushort>(h23 & 0xFFFFu)),
        nvfp_f16_bits_to_f32(static_cast<ushort>(h23 >> 16))
    );
#else
    return make_float4(
        nvfp_decode_f8e4m3(static_cast<uchar>(pk & 255u)),
        nvfp_decode_f8e4m3(static_cast<uchar>((pk >> 8) & 255u)),
        nvfp_decode_f8e4m3(static_cast<uchar>((pk >> 16) & 255u)),
        nvfp_decode_f8e4m3(static_cast<uchar>(pk >> 24))
    );
#endif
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
    for (uint blk = lane; blk < num_blocks; blk += 32u) {
        float sc = nvfp_decode_f8e4m3(s_row[blk]);
        uint k0 = blk << 4;
        const ushort* wp = w_row + (blk << 2);
        float4 w0 = nvfp_decode_fp4_u16(wp[0]);
        float4 w1 = nvfp_decode_fp4_u16(wp[1]);
        float4 w2 = nvfp_decode_fp4_u16(wp[2]);
        float4 w3 = nvfp_decode_fp4_u16(wp[3]);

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
    for (uint blk = lane; blk < num_blocks; blk += 32u) {
        float sc = nvfp_ue8m0_to_float(s_row[blk]);
        uint k0 = blk << 5;
        float bdot = 0.0f;
        #pragma unroll
        for (uint sub = 0u; sub < 8u; ++sub) {
            float4 wv = nvfp_decode_fp8_u32(w_row[(blk << 3) + sub]);
            float4 av = bf16x4_to_f32x4(a_row + k0 + (sub << 2));
            bdot += tensa_dot4(av, wv);
        }
        acc = fmaf(bdot, sc, acc);
    }
    return simd_sum(acc);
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
    constexpr uint K_PAD = BK + 4u;
    __shared__ ushort sA[64u * K_PAD];
    __shared__ ushort sB[64u * K_PAD];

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

    for (uint k0 = 0u; k0 < p.K; k0 += BK) {
        // Load A [64, 32] BF16 (16 bf16 = two uint4 / thread).
        ushort* a_dst = sA + lr * K_PAD + lc;
        if (valid_a && k0 + lc + 16u <= p.K) {
            const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(A + static_cast<ulong>(gr) * p.K + k0 + lc));
            const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(A + static_cast<ulong>(gr) * p.K + k0 + lc + 8u));
            a_dst[0]  = static_cast<ushort>(v0.x & 0xffffu); a_dst[1]  = static_cast<ushort>(v0.x >> 16);
            a_dst[2]  = static_cast<ushort>(v0.y & 0xffffu); a_dst[3]  = static_cast<ushort>(v0.y >> 16);
            a_dst[4]  = static_cast<ushort>(v0.z & 0xffffu); a_dst[5]  = static_cast<ushort>(v0.z >> 16);
            a_dst[6]  = static_cast<ushort>(v0.w & 0xffffu); a_dst[7]  = static_cast<ushort>(v0.w >> 16);
            a_dst[8]  = static_cast<ushort>(v1.x & 0xffffu); a_dst[9]  = static_cast<ushort>(v1.x >> 16);
            a_dst[10] = static_cast<ushort>(v1.y & 0xffffu); a_dst[11] = static_cast<ushort>(v1.y >> 16);
            a_dst[12] = static_cast<ushort>(v1.z & 0xffffu); a_dst[13] = static_cast<ushort>(v1.z >> 16);
            a_dst[14] = static_cast<ushort>(v1.w & 0xffffu); a_dst[15] = static_cast<ushort>(v1.w >> 16);
        } else {
#pragma unroll
            for (uint i = 0u; i < 16u; ++i) a_dst[i] = 0u;
        }

        // Dequantize 1 exact NVFP4 [1, 16] block per thread into sB [64, 32] BF16.
        ushort* b_dst = sB + lr * K_PAD + lc;
        if (valid_b && k0 + lc + 16u <= p.K) {
            const uint blk = (k0 + lc) >> 4;
            const float sc = nvfp_decode_f8e4m3(__ldg(WS + static_cast<ulong>(gc) * scale_cols + blk));
            const uint2 pk = __ldg(reinterpret_cast<const uint2*>(
                W + static_cast<ulong>(gc) * packed_cols + (blk << 3)));
            b_dst[0]  = f32_to_bf16(nvfp_decode_fp4_nibble( pk.x        & 0xFu) * sc);
            b_dst[1]  = f32_to_bf16(nvfp_decode_fp4_nibble((pk.x >>  4) & 0xFu) * sc);
            b_dst[2]  = f32_to_bf16(nvfp_decode_fp4_nibble((pk.x >>  8) & 0xFu) * sc);
            b_dst[3]  = f32_to_bf16(nvfp_decode_fp4_nibble((pk.x >> 12) & 0xFu) * sc);
            b_dst[4]  = f32_to_bf16(nvfp_decode_fp4_nibble((pk.x >> 16) & 0xFu) * sc);
            b_dst[5]  = f32_to_bf16(nvfp_decode_fp4_nibble((pk.x >> 20) & 0xFu) * sc);
            b_dst[6]  = f32_to_bf16(nvfp_decode_fp4_nibble((pk.x >> 24) & 0xFu) * sc);
            b_dst[7]  = f32_to_bf16(nvfp_decode_fp4_nibble((pk.x >> 28) & 0xFu) * sc);
            b_dst[8]  = f32_to_bf16(nvfp_decode_fp4_nibble( pk.y        & 0xFu) * sc);
            b_dst[9]  = f32_to_bf16(nvfp_decode_fp4_nibble((pk.y >>  4) & 0xFu) * sc);
            b_dst[10] = f32_to_bf16(nvfp_decode_fp4_nibble((pk.y >>  8) & 0xFu) * sc);
            b_dst[11] = f32_to_bf16(nvfp_decode_fp4_nibble((pk.y >> 12) & 0xFu) * sc);
            b_dst[12] = f32_to_bf16(nvfp_decode_fp4_nibble((pk.y >> 16) & 0xFu) * sc);
            b_dst[13] = f32_to_bf16(nvfp_decode_fp4_nibble((pk.y >> 20) & 0xFu) * sc);
            b_dst[14] = f32_to_bf16(nvfp_decode_fp4_nibble((pk.y >> 24) & 0xFu) * sc);
            b_dst[15] = f32_to_bf16(nvfp_decode_fp4_nibble((pk.y >> 28) & 0xFu) * sc);
        } else {
#pragma unroll
            for (uint i = 0u; i < 16u; ++i) b_dst[i] = 0u;
        }
        __syncthreads();

#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            const uint kc0 = ks * 16u + tid4 * 2u;
            const uint kc1 = kc0 + 8u;
            uint a_frag[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const ushort* ap0 = sA + (wm * 32u + static_cast<uint>(mi) * 16u + gid) * K_PAD;
                const ushort* ap1 = ap0 + 8u * K_PAD;
                a_frag[mi][0] = tensa_pack_bf16x2(ap0[kc0], ap0[kc0 + 1u]);
                a_frag[mi][1] = tensa_pack_bf16x2(ap1[kc0], ap1[kc0 + 1u]);
                a_frag[mi][2] = tensa_pack_bf16x2(ap0[kc1], ap0[kc1 + 1u]);
                a_frag[mi][3] = tensa_pack_bf16x2(ap1[kc1], ap1[kc1 + 1u]);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const ushort* bp = sB + (wn * 32u + static_cast<uint>(ni) * 8u + gid) * K_PAD;
                const uint b_frag[2] = {
                    tensa_pack_bf16x2(bp[kc0], bp[kc0 + 1u]),
                    tensa_pack_bf16x2(bp[kc1], bp[kc1 + 1u]),
                };
                tensa_mma_m16n8k16_tc(acc[0][ni], a_frag[0], b_frag, acc[0][ni]);
                tensa_mma_m16n8k16_tc(acc[1][ni], a_frag[1], b_frag, acc[1][ni]);
            }
        }
        __syncthreads();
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
        const ushort* wg_row = reinterpret_cast<const ushort*>(W13 + gate_row_idx * row_w_bytes);
        const uchar* sg_row = WS13 + gate_row_idx * row_s_bytes;
        const ushort* wu_row = reinterpret_cast<const ushort*>(W13 + up_row_idx * row_w_bytes);
        const uchar* su_row = WS13 + up_row_idx * row_s_bytes;

        uint num_blocks = p.hidden_dim >> 4;
        for (uint blk = h_lane; blk < num_blocks; blk += 16u) {
            uint k0 = blk << 4;
            float4 a0 = bf16x4_to_f32x4(x_row + k0);
            float4 a1 = bf16x4_to_f32x4(x_row + k0 + 4u);
            float4 a2 = bf16x4_to_f32x4(x_row + k0 + 8u);
            float4 a3 = bf16x4_to_f32x4(x_row + k0 + 12u);

            const ushort* wgp = wg_row + (blk << 2);
            float gdot = tensa_dot4(a0, nvfp_decode_fp4_u16(wgp[0]))
                       + tensa_dot4(a1, nvfp_decode_fp4_u16(wgp[1]))
                       + tensa_dot4(a2, nvfp_decode_fp4_u16(wgp[2]))
                       + tensa_dot4(a3, nvfp_decode_fp4_u16(wgp[3]));
            acc_g = fmaf(gdot, nvfp_decode_f8e4m3(sg_row[blk]), acc_g);

            const ushort* wup = wu_row + (blk << 2);
            float udot = tensa_dot4(a0, nvfp_decode_fp4_u16(wup[0]))
                       + tensa_dot4(a1, nvfp_decode_fp4_u16(wup[1]))
                       + tensa_dot4(a2, nvfp_decode_fp4_u16(wup[2]))
                       + tensa_dot4(a3, nvfp_decode_fp4_u16(wup[3]));
            acc_u = fmaf(udot, nvfp_decode_f8e4m3(su_row[blk]), acc_u);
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

    uint sub = lane >> 3;
    uint sub_lane = lane & 7u;
    ulong row_w_bytes = static_cast<ulong>(p.inter_dim >> 1);
    ulong row_s_bytes = static_cast<ulong>(p.inter_dim >> 4);
    uint num_blocks = p.inter_dim >> 4;
    float acc = 0.0f;
    for (uint k = sub; k < p.top_k; k += 4u) {
        uint pair_idx = tok * p.top_k + k;
        uint exp_id = TopKIdx[pair_idx];
        if (exp_id >= p.num_experts) continue;
        float rw_scale = (Amax[exp_id] / p.outer_denom) * TopKW[pair_idx];
        ulong w_row_idx = static_cast<ulong>(exp_id) * p.hidden_dim + out_row;
        const bf16_t* a_row = Inter + static_cast<ulong>(pair_idx) * p.inter_dim;
        const ushort* w_row = reinterpret_cast<const ushort*>(W2 + w_row_idx * row_w_bytes);
        const uchar* s_row = WS2 + w_row_idx * row_s_bytes;
        float k_acc = 0.0f;
        for (uint blk = sub_lane; blk < num_blocks; blk += 8u) {
            float sc = nvfp_decode_f8e4m3(s_row[blk]);
            uint k0 = blk << 4;
            const ushort* wp = w_row + (blk << 2);
            float bdot = tensa_dot4(bf16x4_to_f32x4(a_row + k0),       nvfp_decode_fp4_u16(wp[0]))
                       + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 4u),  nvfp_decode_fp4_u16(wp[1]))
                       + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 8u),  nvfp_decode_fp4_u16(wp[2]))
                       + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 12u), nvfp_decode_fp4_u16(wp[3]));
            k_acc = fmaf(bdot, sc, k_acc);
        }
        acc = fmaf(k_acc, rw_scale, acc);
    }
    float total = simd_sum(acc);
    if (lane == 0u) {
        Out[static_cast<ulong>(tok) * p.hidden_dim + out_row] = total;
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
            float gdot = tensa_dot4(a0, nvfp_decode_fp8_u32(wg[0]))
                       + tensa_dot4(a1, nvfp_decode_fp8_u32(wg[1]))
                       + tensa_dot4(a2, nvfp_decode_fp8_u32(wg[2]))
                       + tensa_dot4(a3, nvfp_decode_fp8_u32(wg[3]))
                       + tensa_dot4(a4, nvfp_decode_fp8_u32(wg[4]))
                       + tensa_dot4(a5, nvfp_decode_fp8_u32(wg[5]))
                       + tensa_dot4(a6, nvfp_decode_fp8_u32(wg[6]))
                       + tensa_dot4(a7, nvfp_decode_fp8_u32(wg[7]));
            acc_g = fmaf(gdot, nvfp_ue8m0_to_float(sg_row[blk]), acc_g);

            const uint* wu = wu_row + (blk << 3);
            float udot = tensa_dot4(a0, nvfp_decode_fp8_u32(wu[0]))
                       + tensa_dot4(a1, nvfp_decode_fp8_u32(wu[1]))
                       + tensa_dot4(a2, nvfp_decode_fp8_u32(wu[2]))
                       + tensa_dot4(a3, nvfp_decode_fp8_u32(wu[3]))
                       + tensa_dot4(a4, nvfp_decode_fp8_u32(wu[4]))
                       + tensa_dot4(a5, nvfp_decode_fp8_u32(wu[5]))
                       + tensa_dot4(a6, nvfp_decode_fp8_u32(wu[6]))
                       + tensa_dot4(a7, nvfp_decode_fp8_u32(wu[7]));
            acc_u = fmaf(udot, nvfp_ue8m0_to_float(su_row[blk]), acc_u);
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

    uint sub = lane >> 3;
    uint sub_lane = lane & 7u;
    ulong row_w_bytes = static_cast<ulong>(p.inter_dim);
    ulong row_s_bytes = static_cast<ulong>(p.inter_dim >> 5);
    uint num_blocks = p.inter_dim >> 5;
    float acc = 0.0f;
    for (uint k = sub; k < p.top_k; k += 4u) {
        uint pair_idx = tok * p.top_k + k;
        uint exp_id = TopKIdx[pair_idx];
        if (exp_id >= p.num_experts) continue;
        float rw = TopKW[pair_idx];
        ulong w_row_idx = static_cast<ulong>(exp_id) * p.hidden_dim + out_row;
        const bf16_t* a_row = Inter + static_cast<ulong>(pair_idx) * p.inter_dim;
        const uint* w_row = reinterpret_cast<const uint*>(W2 + w_row_idx * row_w_bytes);
        const uchar* s_row = WS2 + w_row_idx * row_s_bytes;
        float k_acc = 0.0f;
        for (uint blk = sub_lane; blk < num_blocks; blk += 8u) {
            float sc = nvfp_ue8m0_to_float(s_row[blk]);
            uint k0 = blk << 5;
            const uint* wp = w_row + (blk << 3);
            float bdot = tensa_dot4(bf16x4_to_f32x4(a_row + k0),       nvfp_decode_fp8_u32(wp[0]))
                       + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 4u),  nvfp_decode_fp8_u32(wp[1]))
                       + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 8u),  nvfp_decode_fp8_u32(wp[2]))
                       + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 12u), nvfp_decode_fp8_u32(wp[3]))
                       + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 16u), nvfp_decode_fp8_u32(wp[4]))
                       + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 20u), nvfp_decode_fp8_u32(wp[5]))
                       + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 24u), nvfp_decode_fp8_u32(wp[6]))
                       + tensa_dot4(bf16x4_to_f32x4(a_row + k0 + 28u), nvfp_decode_fp8_u32(wp[7]));
            k_acc = fmaf(bdot, sc, k_acc);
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
        uint running = 0u;
        for (uint e = 0u; e < p.num_experts; ++e) {
            tg_tile_off[e] = running;
            running += (tg_cnt[e] + 7u) >> 3;
        }
        TileCount[0] = running;
        TileCount[1] = 0u;
        TileCount[2] = running;
    }
    __syncthreads();

    for (uint pair = tid; pair < pairs; pair += 128u) {
        uint e = TopKIdx[pair];
        if (e >= p.num_experts) continue;
        uint slot = atomicAdd(&tg_cursor[e], 1u);
        uint tile_idx = tg_tile_off[e] + (slot >> 3);
        uint lane8 = slot & 7u;
        if (lane8 == 0u) {
            uint rem = tg_cnt[e] - (slot & ~7u);
            Tiles[tile_idx].exp_id = e;
            Tiles[tile_idx].cnt = (rem < 8u) ? rem : 8u;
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
