#include "common.cuh"

// SM80+ Marlin-style 3-Stage cp.async Register-Direct Quantized Tensor Core Kernels (4-bit & 8-bit):
//
// 1. GPU-side load-time weight repacking (~50 ms total for 35B on A100, zero extra VRAM):
//    - marlin_repack_{4,8}b:         [N, K] MLX affine -> [ceil(N/16), K/64, 32 lanes] MMA-order tiles
//    - marlin_repack_gate_up_{4,8}b: paired (gate[E,I,K], up[E,I,K]) -> [E, I/8, K/64, 32 lanes]
//                                    where n0=gate[8] and n1=up[8] live in the SAME uint4 load!
// 2. Dense 3-Stage cp.async Marlin GEMM (handles M=1..512 with deterministic Split-K):
//    - qmm_marlin{16,32}_{4,8}b:        BN=64, BK=64, 3-stage cp.async on A + compressed W + SB
//    - qmm_marlin_swiglu{16,32}_{4,8}b: fused shared_gate_up + SwiGLU (eliminates 40 swiglu launches)
// 3. Fused HC Up + Post-Mix + Inject Marlin:
//    - hc_up_post_mix_marlin{16,32}_{4,8}b: 128 blocks (4 warps = 4 HC streams), single-pass sA +
//                                           3-stage cp.async compressed W
// 4. Dynamic Non-Empty Task Queue + Persistent 2-Warp Fine-Grained Marlin MoE:
//    - moe_build_marlin_tasks_native:    bucket-sort + flat BM=16 non-empty task queue
//    - moe_marlin_gate_up_swiglu_4b:     persistent 864-CTA 2-warp loop, BN_OUT=16, 3-stage cp.async
//    - moe_marlin_down_4b:               persistent 864-CTA 2-warp loop, BN=32, 3-stage cp.async

namespace marlin_detail {

struct MarlinRepackParams {
    uint N;
    uint K;
    uint G;
    uint E;
};

struct MarlinGemmParams {
    uint M;
    uint N;
    uint K;
    uint split_k;
};

struct MarlinHcUpParams {
    uint S;
    uint HC;
    uint D;
    uint lowrank;
    uint down_dim;
    uint emit_inject;
};

struct MarlinHcInjectNormDownParams {
    uint S;
    uint HC;
    uint D;
    uint N;
    uint inject_mode;  // 0 = none, 1 = bf16 prev_x, 2 = f32 prev_x
    float eps;
};

struct MarlinMoeParams {
    uint S;
    uint D;
    uint I;
    uint E;
    uint top_k;
    uint grid_x;
};

__device__ __forceinline__ uint ctz_u32(uint x) {
    return x == 0u ? 32u : static_cast<uint>(__ffs(static_cast<int>(x)) - 1);
}

__device__ __forceinline__ uint swizzle_c4(uint row, uint c4) {
    return (row << 2) | (c4 ^ (row & 3u));
}

__device__ __forceinline__ uint read_nibble_mlx(const uchar* row_w, uint k) {
    const uchar bv = row_w[k >> 1];
    return (k & 1u) ? static_cast<uint>(bv >> 4) : static_cast<uint>(bv & 0xFu);
}

// Packs 4 nibbles from row0 (`v0,v1,v2,v3`) and 4 nibbles from row1 (`u0,u1,u2,u3`) into a
// bf16x2-friendly word: low16 = (v0,v2,u0,u2), high16 = (v1,v3,u1,u3) so each `lop3.b32` yields a
// ready-to-FMA `bf16x2` pair `(128+q_even, 128+q_odd)` in 1 instruction!
__device__ __forceinline__ uint pack_8_nibbles_bf16x2(
    const uchar* w0,
    const uchar* w1,
    uint k_off,
    uint tid4
) {
    const uint k0 = k_off + tid4 * 2u;
    const uint k8 = k0 + 8u;
    const uint v0 = (w0 != nullptr) ? read_nibble_mlx(w0, k0) : 0u;
    const uint v1 = (w0 != nullptr) ? read_nibble_mlx(w0, k0 + 1u) : 0u;
    const uint v2 = (w0 != nullptr) ? read_nibble_mlx(w0, k8) : 0u;
    const uint v3 = (w0 != nullptr) ? read_nibble_mlx(w0, k8 + 1u) : 0u;
    const uint u0 = (w1 != nullptr) ? read_nibble_mlx(w1, k0) : 0u;
    const uint u1 = (w1 != nullptr) ? read_nibble_mlx(w1, k0 + 1u) : 0u;
    const uint u2 = (w1 != nullptr) ? read_nibble_mlx(w1, k8) : 0u;
    const uint u3 = (w1 != nullptr) ? read_nibble_mlx(w1, k8 + 1u) : 0u;
    const uint lo16 = v0 | (v2 << 4) | (u0 << 8) | (u2 << 12);
    const uint hi16 = v1 | (v3 << 4) | (u1 << 8) | (u3 << 12);
    return lo16 | (hi16 << 16);
}

__device__ __forceinline__ uint pack_4_bytes_row(const uchar* row_w, uint k_off, uint tid4) {
    const uint k0 = k_off + tid4 * 2u;
    const uint k8 = k0 + 8u;
    const uint v0 = static_cast<uint>(row_w[k0]);
    const uint v1 = static_cast<uint>(row_w[k0 + 1u]);
    const uint v2 = static_cast<uint>(row_w[k8]);
    const uint v3 = static_cast<uint>(row_w[k8 + 1u]);
    return v0 | (v1 << 8) | (v2 << 16) | (v3 << 24);
}

// -----------------------------------------------------------------------------------------------
// 1. GPU-side Repack Kernels (1 warp = 32 lanes per (n_tile=16, k_tile=64) tile)
// -----------------------------------------------------------------------------------------------

__device__ __forceinline__ void repack_4b_tile(
    const uchar* __restrict__ w_q,
    const bfloat* __restrict__ scales,
    const bfloat* __restrict__ biases,
    uint4* __restrict__ out_w,
    uint* __restrict__ out_sb,
    uint n_tile,
    uint k_tile,
    uint e,
    uint N,
    uint K,
    uint g_shift
) {
    const uint lane = thread_index_in_simdgroup();
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint n_tiles = (N + 15u) >> 4;
    const uint k_tiles = K >> 6;
    const uint n_groups = K >> g_shift;
    const size_t row_bytes = static_cast<size_t>(K) >> 1;
    const size_t e_row_base = static_cast<size_t>(e) * static_cast<size_t>(N);
    const size_t tile_idx = (static_cast<size_t>(e) * static_cast<size_t>(n_tiles) + static_cast<size_t>(n_tile)) *
                                static_cast<size_t>(k_tiles) +
                            static_cast<size_t>(k_tile);

    const uint r0 = n_tile * 16u + gid;
    const uint r1 = r0 + 8u;
    const uchar* w0 = (r0 < N) ? (w_q + (e_row_base + static_cast<size_t>(r0)) * row_bytes) : nullptr;
    const uchar* w1 = (r1 < N) ? (w_q + (e_row_base + static_cast<size_t>(r1)) * row_bytes) : nullptr;

    uint words[4];
    const uint k_base = k_tile * 64u;
#pragma unroll
    for (uint ks = 0u; ks < 4u; ++ks) {
        const uint k_off = k_base + ks * 16u;
        words[ks] = pack_8_nibbles_bf16x2(w0, w1, k_off, tid4);
    }
    out_w[tile_idx * 32u + lane] = make_uint4(words[0], words[1], words[2], words[3]);

    if (lane < 16u) {
        const uint r = n_tile * 16u + lane;
        const uint g_idx = k_base >> g_shift;
        uint packed_sb = 0u;
        if (r < N) {
            const size_t sb_off = (e_row_base + static_cast<size_t>(r)) * static_cast<size_t>(n_groups) + g_idx;
            packed_sb = static_cast<uint>(scales[sb_off].bits) | (static_cast<uint>(biases[sb_off].bits) << 16);
        }
        out_sb[tile_idx * 16u + lane] = packed_sb;
    }
}

__device__ __forceinline__ void repack_8b_tile(
    const uchar* __restrict__ w_q,
    const bfloat* __restrict__ scales,
    const bfloat* __restrict__ biases,
    uint4* __restrict__ out_w,
    uint* __restrict__ out_sb,
    uint n_tile,
    uint k_tile,
    uint e,
    uint N,
    uint K,
    uint g_shift
) {
    const uint lane = thread_index_in_simdgroup();
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint n_tiles = (N + 15u) >> 4;
    const uint k_tiles = K >> 6;
    const uint n_groups = K >> g_shift;
    const size_t row_bytes = static_cast<size_t>(K);
    const size_t e_row_base = static_cast<size_t>(e) * static_cast<size_t>(N);
    const size_t tile_idx = (static_cast<size_t>(e) * static_cast<size_t>(n_tiles) + static_cast<size_t>(n_tile)) *
                                static_cast<size_t>(k_tiles) +
                            static_cast<size_t>(k_tile);

    const uint r0 = n_tile * 16u + gid;
    const uint r1 = r0 + 8u;
    const uchar* w0 = (r0 < N) ? (w_q + (e_row_base + static_cast<size_t>(r0)) * row_bytes) : nullptr;
    const uchar* w1 = (r1 < N) ? (w_q + (e_row_base + static_cast<size_t>(r1)) * row_bytes) : nullptr;

    const uint k_base = k_tile * 64u;
    uint w_n0[4];
    uint w_n1[4];
#pragma unroll
    for (uint ks = 0u; ks < 4u; ++ks) {
        const uint k_off = k_base + ks * 16u;
        w_n0[ks] = (w0 != nullptr) ? pack_4_bytes_row(w0, k_off, tid4) : 0u;
        w_n1[ks] = (w1 != nullptr) ? pack_4_bytes_row(w1, k_off, tid4) : 0u;
    }
    out_w[(tile_idx * 2u + 0u) * 32u + lane] = make_uint4(w_n0[0], w_n1[0], w_n0[1], w_n1[1]);
    out_w[(tile_idx * 2u + 1u) * 32u + lane] = make_uint4(w_n0[2], w_n1[2], w_n0[3], w_n1[3]);

    if (lane < 16u) {
        const uint r = n_tile * 16u + lane;
        const uint g_idx = k_base >> g_shift;
        uint packed_sb = 0u;
        if (r < N) {
            const size_t sb_off = (e_row_base + static_cast<size_t>(r)) * static_cast<size_t>(n_groups) + g_idx;
            packed_sb = static_cast<uint>(scales[sb_off].bits) | (static_cast<uint>(biases[sb_off].bits) << 16);
        }
        out_sb[tile_idx * 16u + lane] = packed_sb;
    }
}

__device__ __forceinline__ uint read_6b_mlx(const uchar* row_w, uint k) {
    const uint bit_off = k * 6u;
    const uint b_off = bit_off >> 3;
    const uint sh = bit_off & 7u;
    uint raw = static_cast<uint>(row_w[b_off]);
    if (sh > 2u) {
        raw |= static_cast<uint>(row_w[b_off + 1u]) << 8;
    }
    return (raw >> sh) & 0x3Fu;
}

__device__ __forceinline__ uint pack_4_6b_as_8b_row(const uchar* row_w, uint k_off, uint tid4) {
    const uint k0 = k_off + tid4 * 2u;
    const uint k8 = k0 + 8u;
    const uint v0 = read_6b_mlx(row_w, k0);
    const uint v1 = read_6b_mlx(row_w, k0 + 1u);
    const uint v2 = read_6b_mlx(row_w, k8);
    const uint v3 = read_6b_mlx(row_w, k8 + 1u);
    return v0 | (v1 << 8) | (v2 << 16) | (v3 << 24);
}

__device__ __forceinline__ void repack_6b_to_8b_tile(
    const uchar* __restrict__ w_q,
    const bfloat* __restrict__ scales,
    const bfloat* __restrict__ biases,
    uint4* __restrict__ out_w,
    uint* __restrict__ out_sb,
    uint n_tile,
    uint k_tile,
    uint e,
    uint N,
    uint K,
    uint g_shift
) {
    const uint lane = thread_index_in_simdgroup();
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint n_tiles = (N + 15u) >> 4;
    const uint k_tiles = K >> 6;
    const uint n_groups = K >> g_shift;
    const size_t row_bytes = (static_cast<size_t>(K) * 6u) >> 3;
    const size_t e_row_base = static_cast<size_t>(e) * static_cast<size_t>(N);
    const size_t tile_idx = (static_cast<size_t>(e) * static_cast<size_t>(n_tiles) + static_cast<size_t>(n_tile)) *
                                static_cast<size_t>(k_tiles) +
                            static_cast<size_t>(k_tile);

    const uint r0 = n_tile * 16u + gid;
    const uint r1 = r0 + 8u;
    const uchar* w0 = (r0 < N) ? (w_q + (e_row_base + static_cast<size_t>(r0)) * row_bytes) : nullptr;
    const uchar* w1 = (r1 < N) ? (w_q + (e_row_base + static_cast<size_t>(r1)) * row_bytes) : nullptr;

    const uint k_base = k_tile * 64u;
    uint w_n0[4];
    uint w_n1[4];
#pragma unroll
    for (uint ks = 0u; ks < 4u; ++ks) {
        const uint k_off = k_base + ks * 16u;
        w_n0[ks] = (w0 != nullptr) ? pack_4_6b_as_8b_row(w0, k_off, tid4) : 0u;
        w_n1[ks] = (w1 != nullptr) ? pack_4_6b_as_8b_row(w1, k_off, tid4) : 0u;
    }
    out_w[(tile_idx * 2u + 0u) * 32u + lane] = make_uint4(w_n0[0], w_n1[0], w_n0[1], w_n1[1]);
    out_w[(tile_idx * 2u + 1u) * 32u + lane] = make_uint4(w_n0[2], w_n1[2], w_n0[3], w_n1[3]);

    if (lane < 16u) {
        const uint r = n_tile * 16u + lane;
        const uint g_idx = k_base >> g_shift;
        uint packed_sb = 0u;
        if (r < N) {
            const size_t sb_off = (e_row_base + static_cast<size_t>(r)) * static_cast<size_t>(n_groups) + g_idx;
            packed_sb = static_cast<uint>(scales[sb_off].bits) | (static_cast<uint>(biases[sb_off].bits) << 16);
        }
        out_sb[tile_idx * 16u + lane] = packed_sb;
    }
}

template <int BITS>
__device__ __forceinline__ void repack_gate_up_tile(
    const uchar* __restrict__ gate_w,
    const bfloat* __restrict__ gate_s,
    const bfloat* __restrict__ gate_b,
    const uchar* __restrict__ up_w,
    const bfloat* __restrict__ up_s,
    const bfloat* __restrict__ up_b,
    uint4* __restrict__ out_w,
    uint* __restrict__ out_sb,
    uint pair_tile,
    uint k_tile,
    uint e,
    uint I,
    uint K,
    uint g_shift
) {
    const uint lane = thread_index_in_simdgroup();
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint pair_tiles = (I + 7u) >> 3;
    const uint k_tiles = K >> 6;
    const uint n_groups = K >> g_shift;
    const size_t row_bytes = (static_cast<size_t>(K) * static_cast<size_t>(BITS)) >> 3;
    const size_t e_row_base = static_cast<size_t>(e) * static_cast<size_t>(I);
    const size_t tile_idx = (static_cast<size_t>(e) * static_cast<size_t>(pair_tiles) + static_cast<size_t>(pair_tile)) *
                                static_cast<size_t>(k_tiles) +
                            static_cast<size_t>(k_tile);

    const uint r = pair_tile * 8u + gid;
    const uchar* wg = (r < I) ? (gate_w + (e_row_base + static_cast<size_t>(r)) * row_bytes) : nullptr;
    const uchar* wu = (r < I) ? (up_w + (e_row_base + static_cast<size_t>(r)) * row_bytes) : nullptr;
    const uint k_base = k_tile * 64u;

    if constexpr (BITS == 4) {
        uint words[4];
#pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            const uint k_off = k_base + ks * 16u;
            words[ks] = pack_8_nibbles_bf16x2(wg, wu, k_off, tid4);
        }
        out_w[tile_idx * 32u + lane] = make_uint4(words[0], words[1], words[2], words[3]);
    } else {
        uint w_g[4];
        uint w_u[4];
#pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            const uint k_off = k_base + ks * 16u;
            w_g[ks] = (wg != nullptr) ? pack_4_bytes_row(wg, k_off, tid4) : 0u;
            w_u[ks] = (wu != nullptr) ? pack_4_bytes_row(wu, k_off, tid4) : 0u;
        }
        out_w[(tile_idx * 2u + 0u) * 32u + lane] = make_uint4(w_g[0], w_u[0], w_g[1], w_u[1]);
        out_w[(tile_idx * 2u + 1u) * 32u + lane] = make_uint4(w_g[2], w_u[2], w_g[3], w_u[3]);
    }

    if (lane < 16u) {
        const uint is_up = lane >> 3;
        const uint r_sb = pair_tile * 8u + (lane & 7u);
        const uint g_idx = k_base >> g_shift;
        uint packed_sb = 0u;
        if (r_sb < I) {
            const size_t sb_off = (e_row_base + static_cast<size_t>(r_sb)) * static_cast<size_t>(n_groups) + g_idx;
            if (is_up == 0u) {
                packed_sb = static_cast<uint>(gate_s[sb_off].bits) | (static_cast<uint>(gate_b[sb_off].bits) << 16);
            } else {
                packed_sb = static_cast<uint>(up_s[sb_off].bits) | (static_cast<uint>(up_b[sb_off].bits) << 16);
            }
        }
        out_sb[tile_idx * 16u + lane] = packed_sb;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// -----------------------------------------------------------------------------------------------
// 2. SM80+ Register-Direct Dequantization & Compressed SMEM Staging Helpers
// -----------------------------------------------------------------------------------------------

__device__ __forceinline__ uint4 q4_ldcs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint lop3_and_or(uint a, uint b, uint c) {
    uint d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ uint fma_bf16x2_u32(uint a, uint b, uint c) {
    uint d;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// SM80 vectorized 4-bit -> bf16x2 dequantization (12 instructions for all 8 weights, bit-exact):
// `lop3` builds `(bf16(128+q_even), bf16(128+q_odd))`, `fma.rn.bf16x2(u, 1.0, -128.0)` extracts
// exact integer `bf16(q)` with zero cancellation error, and `fma.rn.bf16x2(q, sc, bi)` applies
// single-rounding affine scale+bias directly in bf16x2!
__device__ __forceinline__ void dequant_4b_k16(
    uint w,
    uint sc0_2,
    uint bi0_2,
    uint sc1_2,
    uint bi1_2,
    uint (&b0)[2],
    uint (&b1)[2]
) {
    constexpr uint MASK = 0x000F000Fu;
    constexpr uint EXP128 = 0x43004300u;    // bf16x2(+128.0, +128.0)
    constexpr uint ONE_BF2 = 0x3F803F80u;   // bf16x2(+1.0, +1.0)
    constexpr uint NEG128 = 0xC300C300u;    // bf16x2(-128.0, -128.0)
    const uint u0 = lop3_and_or(w, MASK, EXP128);
    const uint u1 = lop3_and_or(w >> 4, MASK, EXP128);
    const uint u2 = lop3_and_or(w >> 8, MASK, EXP128);
    const uint u3 = lop3_and_or(w >> 12, MASK, EXP128);
    b0[0] = fma_bf16x2_u32(fma_bf16x2_u32(u0, ONE_BF2, NEG128), sc0_2, bi0_2);
    b0[1] = fma_bf16x2_u32(fma_bf16x2_u32(u1, ONE_BF2, NEG128), sc0_2, bi0_2);
    b1[0] = fma_bf16x2_u32(fma_bf16x2_u32(u2, ONE_BF2, NEG128), sc1_2, bi1_2);
    b1[1] = fma_bf16x2_u32(fma_bf16x2_u32(u3, ONE_BF2, NEG128), sc1_2, bi1_2);
}

__device__ __forceinline__ void dequant_8b_row_k16(uint w, float sc, float bi_adj, uint (&b)[2]) {
    const float f0 = __uint_as_float(0x43800000u | ((w & 0x000000FFu) << 15));
    const float f1 = __uint_as_float(0x43800000u | ((w & 0x0000FF00u) << 7));
    const float f2 = __uint_as_float(0x43800000u | ((w & 0x00FF0000u) >> 1));
    const float f3 = __uint_as_float(0x43800000u | ((w & 0xFF000000u) >> 9));
    b[0] = q4_f32x2_to_bf16x2(fmaf(f0, sc, bi_adj), fmaf(f1, sc, bi_adj));
    b[1] = q4_f32x2_to_bf16x2(fmaf(f2, sc, bi_adj), fmaf(f3, sc, bi_adj));
}

__device__ __forceinline__ float2 marlin_ldcg_f32x2(const float* p) {
    float2 v;
    asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p));
    return v;
}

template <int BITS, bool USE_LDG = true>
__device__ __forceinline__ void marlin_dot_k64_1row(
    const bfloat* __restrict__ x_row,
    uint k_base,
    const uint4* w_tile,
    const uint* sb_tile,
    uint lane,
    float& acc0,
    float& acc1
) {
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint sb0 = sb_tile[gid];
    const uint sb1 = sb_tile[8u + gid];
    const float sc0 = __uint_as_float(sb0 << 16);
    const float bi0 = __uint_as_float(sb0 & 0xffff0000u);
    const float sc1 = __uint_as_float(sb1 << 16);
    const float bi1 = __uint_as_float(sb1 & 0xffff0000u);

    auto load_x2 = [&](uint k_off) -> uint {
        const uint* p = reinterpret_cast<const uint*>(x_row + k_off);
        if constexpr (USE_LDG) {
            return __ldg(p);
        } else {
            return *p;
        }
    };

    float sum_x = 0.0f;
    float d0 = 0.0f;
    float d1 = 0.0f;
    if constexpr (BITS == 4) {
        const uint4 q = q4_ldcs_u4(w_tile + lane);
        const uint qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            const uint k_off = k_base + ks * 16u + tid4 * 2u;
            const uint xp0 = load_x2(k_off);
            const uint xp1 = load_x2(k_off + 8u);
            const float x0 = __uint_as_float(xp0 << 16);
            const float x1 = __uint_as_float(xp0 & 0xffff0000u);
            const float x2 = __uint_as_float(xp1 << 16);
            const float x3 = __uint_as_float(xp1 & 0xffff0000u);
            sum_x += (x0 + x1) + (x2 + x3);
            const uint w = qw[ks];
            const float f00 = __uint_as_float(0x41800000u | ((w & 0x0000000Fu) << 19));
            const float f01 = __uint_as_float(0x41800000u | ((w & 0x000F0000u) << 3));
            const float f02 = __uint_as_float(0x41800000u | ((w & 0x000000F0u) << 15));
            const float f03 = __uint_as_float(0x41800000u | ((w & 0x00F00000u) >> 1));
            const float f10 = __uint_as_float(0x41800000u | ((w & 0x00000F00u) << 11));
            const float f11 = __uint_as_float(0x41800000u | ((w & 0x0F000000u) >> 5));
            const float f12 = __uint_as_float(0x41800000u | ((w & 0x0000F000u) << 7));
            const float f13 = __uint_as_float(0x41800000u | ((w & 0xF0000000u) >> 9));
            d0 = fmaf(f00, x0, fmaf(f01, x1, fmaf(f02, x2, fmaf(f03, x3, d0))));
            d1 = fmaf(f10, x0, fmaf(f11, x1, fmaf(f12, x2, fmaf(f13, x3, d1))));
        }
        acc0 = fmaf(sc0, d0, fmaf(fmaf(-16.0f, sc0, bi0), sum_x, acc0));
        acc1 = fmaf(sc1, d1, fmaf(fmaf(-16.0f, sc1, bi1), sum_x, acc1));
    } else {
        const uint4 q0 = w_tile[lane];
        const uint4 q1 = w_tile[32u + lane];
        const uint q_n0[4] = {q0.x, q0.z, q1.x, q1.z};
        const uint q_n1[4] = {q0.y, q0.w, q1.y, q1.w};
#pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            const uint k_off = k_base + ks * 16u + tid4 * 2u;
            const uint xp0 = load_x2(k_off);
            const uint xp1 = load_x2(k_off + 8u);
            const float x0 = __uint_as_float(xp0 << 16);
            const float x1 = __uint_as_float(xp0 & 0xffff0000u);
            const float x2 = __uint_as_float(xp1 << 16);
            const float x3 = __uint_as_float(xp1 & 0xffff0000u);
            sum_x += (x0 + x1) + (x2 + x3);
            const uint w0 = q_n0[ks];
            const uint w1 = q_n1[ks];
            const float f00 = __uint_as_float(0x43800000u | ((w0 & 0x000000FFu) << 15));
            const float f01 = __uint_as_float(0x43800000u | ((w0 & 0x0000FF00u) << 7));
            const float f02 = __uint_as_float(0x43800000u | ((w0 & 0x00FF0000u) >> 1));
            const float f03 = __uint_as_float(0x43800000u | ((w0 & 0xFF000000u) >> 9));
            const float f10 = __uint_as_float(0x43800000u | ((w1 & 0x000000FFu) << 15));
            const float f11 = __uint_as_float(0x43800000u | ((w1 & 0x0000FF00u) << 7));
            const float f12 = __uint_as_float(0x43800000u | ((w1 & 0x00FF0000u) >> 1));
            const float f13 = __uint_as_float(0x43800000u | ((w1 & 0xFF000000u) >> 9));
            d0 = fmaf(f00, x0, fmaf(f01, x1, fmaf(f02, x2, fmaf(f03, x3, d0))));
            d1 = fmaf(f10, x0, fmaf(f11, x1, fmaf(f12, x2, fmaf(f13, x3, d1))));
        }
        acc0 = fmaf(sc0, d0, fmaf(fmaf(-256.0f, sc0, bi0), sum_x, acc0));
        acc1 = fmaf(sc1, d1, fmaf(fmaf(-256.0f, sc1, bi1), sum_x, acc1));
    }
}

template <int BITS, bool USE_LDG = true>
__device__ __forceinline__ void marlin_dot_k64_2row(
    const bfloat* __restrict__ x_row0,
    const bfloat* __restrict__ x_row1,
    uint k_base,
    const uint4* w_tile,
    const uint* sb_tile,
    uint lane,
    float& a00,
    float& a01,
    float& a10,
    float& a11
) {
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint sb0 = sb_tile[gid];
    const uint sb1 = sb_tile[8u + gid];
    const float sc0 = __uint_as_float(sb0 << 16);
    const float bi0 = __uint_as_float(sb0 & 0xffff0000u);
    const float sc1 = __uint_as_float(sb1 << 16);
    const float bi1 = __uint_as_float(sb1 & 0xffff0000u);

    auto load_x2 = [](const bfloat* row, uint k_off) -> uint {
        const uint* p = reinterpret_cast<const uint*>(row + k_off);
        if constexpr (USE_LDG) {
            return __ldg(p);
        } else {
            return *p;
        }
    };

    float sx0 = 0.0f, sx1 = 0.0f;
    float d00 = 0.0f, d01 = 0.0f, d10 = 0.0f, d11 = 0.0f;
    if constexpr (BITS == 4) {
        const uint4 q = q4_ldcs_u4(w_tile + lane);
        const uint qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            const uint k_off = k_base + ks * 16u + tid4 * 2u;
            const uint p00 = load_x2(x_row0, k_off);
            const uint p01 = load_x2(x_row0, k_off + 8u);
            const float x00 = __uint_as_float(p00 << 16);
            const float x01 = __uint_as_float(p00 & 0xffff0000u);
            const float x02 = __uint_as_float(p01 << 16);
            const float x03 = __uint_as_float(p01 & 0xffff0000u);
            sx0 += (x00 + x01) + (x02 + x03);

            const uint p10 = load_x2(x_row1, k_off);
            const uint p11 = load_x2(x_row1, k_off + 8u);
            const float x10 = __uint_as_float(p10 << 16);
            const float x11 = __uint_as_float(p10 & 0xffff0000u);
            const float x12 = __uint_as_float(p11 << 16);
            const float x13 = __uint_as_float(p11 & 0xffff0000u);
            sx1 += (x10 + x11) + (x12 + x13);

            const uint w = qw[ks];
            const float f00 = __uint_as_float(0x41800000u | ((w & 0x0000000Fu) << 19));
            const float f01 = __uint_as_float(0x41800000u | ((w & 0x000F0000u) << 3));
            const float f02 = __uint_as_float(0x41800000u | ((w & 0x000000F0u) << 15));
            const float f03 = __uint_as_float(0x41800000u | ((w & 0x00F00000u) >> 1));
            const float f10 = __uint_as_float(0x41800000u | ((w & 0x00000F00u) << 11));
            const float f11 = __uint_as_float(0x41800000u | ((w & 0x0F000000u) >> 5));
            const float f12 = __uint_as_float(0x41800000u | ((w & 0x0000F000u) << 7));
            const float f13 = __uint_as_float(0x41800000u | ((w & 0xF0000000u) >> 9));
            d00 = fmaf(f00, x00, fmaf(f01, x01, fmaf(f02, x02, fmaf(f03, x03, d00))));
            d01 = fmaf(f10, x00, fmaf(f11, x01, fmaf(f12, x02, fmaf(f13, x03, d01))));
            d10 = fmaf(f00, x10, fmaf(f01, x11, fmaf(f02, x12, fmaf(f03, x13, d10))));
            d11 = fmaf(f10, x10, fmaf(f11, x11, fmaf(f12, x12, fmaf(f13, x13, d11))));
        }
        const float b0a = fmaf(-16.0f, sc0, bi0);
        const float b1a = fmaf(-16.0f, sc1, bi1);
        a00 = fmaf(sc0, d00, fmaf(b0a, sx0, a00));
        a01 = fmaf(sc1, d01, fmaf(b1a, sx0, a01));
        a10 = fmaf(sc0, d10, fmaf(b0a, sx1, a10));
        a11 = fmaf(sc1, d11, fmaf(b1a, sx1, a11));
    } else {
        const uint4 q0 = w_tile[lane];
        const uint4 q1 = w_tile[32u + lane];
        const uint q_n0[4] = {q0.x, q0.z, q1.x, q1.z};
        const uint q_n1[4] = {q0.y, q0.w, q1.y, q1.w};
#pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            const uint k_off = k_base + ks * 16u + tid4 * 2u;
            const uint p00 = load_x2(x_row0, k_off);
            const uint p01 = load_x2(x_row0, k_off + 8u);
            const float x00 = __uint_as_float(p00 << 16);
            const float x01 = __uint_as_float(p00 & 0xffff0000u);
            const float x02 = __uint_as_float(p01 << 16);
            const float x03 = __uint_as_float(p01 & 0xffff0000u);
            sx0 += (x00 + x01) + (x02 + x03);

            const uint p10 = load_x2(x_row1, k_off);
            const uint p11 = load_x2(x_row1, k_off + 8u);
            const float x10 = __uint_as_float(p10 << 16);
            const float x11 = __uint_as_float(p10 & 0xffff0000u);
            const float x12 = __uint_as_float(p11 << 16);
            const float x13 = __uint_as_float(p11 & 0xffff0000u);
            sx1 += (x10 + x11) + (x12 + x13);

            const uint w0 = q_n0[ks];
            const uint w1 = q_n1[ks];
            const float f00 = __uint_as_float(0x43800000u | ((w0 & 0x000000FFu) << 15));
            const float f01 = __uint_as_float(0x43800000u | ((w0 & 0x0000FF00u) << 7));
            const float f02 = __uint_as_float(0x43800000u | ((w0 & 0x00FF0000u) >> 1));
            const float f03 = __uint_as_float(0x43800000u | ((w0 & 0xFF000000u) >> 9));
            const float f10 = __uint_as_float(0x43800000u | ((w1 & 0x000000FFu) << 15));
            const float f11 = __uint_as_float(0x43800000u | ((w1 & 0x0000FF00u) << 7));
            const float f12 = __uint_as_float(0x43800000u | ((w1 & 0x00FF0000u) >> 1));
            const float f13 = __uint_as_float(0x43800000u | ((w1 & 0xFF000000u) >> 9));
            d00 = fmaf(f00, x00, fmaf(f01, x01, fmaf(f02, x02, fmaf(f03, x03, d00))));
            d01 = fmaf(f10, x00, fmaf(f11, x01, fmaf(f12, x02, fmaf(f13, x03, d01))));
            d10 = fmaf(f00, x10, fmaf(f01, x11, fmaf(f02, x12, fmaf(f03, x13, d10))));
            d11 = fmaf(f10, x10, fmaf(f11, x11, fmaf(f12, x12, fmaf(f13, x13, d11))));
        }
        const float b0a = fmaf(-256.0f, sc0, bi0);
        const float b1a = fmaf(-256.0f, sc1, bi1);
        a00 = fmaf(sc0, d00, fmaf(b0a, sx0, a00));
        a01 = fmaf(sc1, d01, fmaf(b1a, sx0, a01));
        a10 = fmaf(sc0, d10, fmaf(b0a, sx1, a10));
        a11 = fmaf(sc1, d11, fmaf(b1a, sx1, a11));
    }
}

__device__ __forceinline__ float reduce_tid4(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

template <int BITS>
__device__ __forceinline__ void cp_async_compressed_w_sb(
    uint4* sW_warp,
    uint* sSB_warp,
    const uint4* __restrict__ w_tile_ptr,
    const uint* __restrict__ sb_tile_ptr,
    uint lane,
    bool warp_valid
) {
    if constexpr (BITS == 4) {
        q4_cp_async_16(sW_warp + lane, warp_valid ? (w_tile_ptr + lane) : w_tile_ptr, warp_valid);
    } else {
        q4_cp_async_16(sW_warp + lane, warp_valid ? (w_tile_ptr + lane) : w_tile_ptr, warp_valid);
        q4_cp_async_16(sW_warp + 32u + lane, warp_valid ? (w_tile_ptr + 32u + lane) : w_tile_ptr, warp_valid);
    }
    if (lane < 4u) {
        q4_cp_async_16(sSB_warp + lane * 4u, warp_valid ? (sb_tile_ptr + lane * 4u) : sb_tile_ptr, warp_valid);
    }
}

template <int BITS, uint M_TILES>
__device__ __forceinline__ void marlin_smem_mma_k64(
    const uint4 (&sA_cur)[2][M_TILES * 16u * 4u],
    const uint4* sW_warp,
    const uint* sSB_warp,
    uint lane,
    uint a_row_off,
    uint a_c4_off,
    float (&c)[M_TILES][2][4]
) {
    const uint gid = lane >> 2;
    const uint sb0 = sSB_warp[gid];
    const uint sb1 = sSB_warp[8u + gid];

    if constexpr (BITS == 4) {
        const uint sc0_2 = (sb0 & 0x0000FFFFu) | (sb0 << 16);
        const uint bi0_2 = (sb0 & 0xFFFF0000u) | (sb0 >> 16);
        const uint sc1_2 = (sb1 & 0x0000FFFFu) | (sb1 << 16);
        const uint bi1_2 = (sb1 & 0xFFFF0000u) | (sb1 >> 16);
        const uint4 q = sW_warp[lane];
        const uint qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            uint b0_0[2], b1_0[2], b0_1[2], b1_1[2];
            dequant_4b_k16(qw[ks * 2u + 0u], sc0_2, bi0_2, sc1_2, bi1_2, b0_0, b1_0);
            dequant_4b_k16(qw[ks * 2u + 1u], sc0_2, bi0_2, sc1_2, bi1_2, b0_1, b1_1);
#pragma unroll
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                uint a0[4], a1[4];
                q4_ldmatrix_x4(a0, sA_cur[ks] + swizzle_c4(mi * 16u + a_row_off, a_c4_off));
                q4_ldmatrix_x4(a1, sA_cur[ks] + swizzle_c4(mi * 16u + a_row_off, 2u + a_c4_off));
                q4_mma_m16n8k16_bf16(c[mi][0], a0, b0_0, c[mi][0]);
                q4_mma_m16n8k16_bf16(c[mi][1], a0, b1_0, c[mi][1]);
                q4_mma_m16n8k16_bf16(c[mi][0], a1, b0_1, c[mi][0]);
                q4_mma_m16n8k16_bf16(c[mi][1], a1, b1_1, c[mi][1]);
            }
        }
    } else {
        const float sc0 = __uint_as_float(sb0 << 16);
        const float bi0 = __uint_as_float(sb0 & 0xffff0000u);
        const float sc1 = __uint_as_float(sb1 << 16);
        const float bi1 = __uint_as_float(sb1 & 0xffff0000u);
        const float bi0_adj = fmaf(-256.0f, sc0, bi0);
        const float bi1_adj = fmaf(-256.0f, sc1, bi1);
        const uint4 q0 = sW_warp[lane];
        const uint4 q1 = sW_warp[32u + lane];
        const uint q_n0[4] = {q0.x, q0.z, q1.x, q1.z};
        const uint q_n1[4] = {q0.y, q0.w, q1.y, q1.w};
#pragma unroll
        for (uint ks = 0u; ks < 2u; ++ks) {
            uint b0_0[2], b1_0[2], b0_1[2], b1_1[2];
            dequant_8b_row_k16(q_n0[ks * 2u + 0u], sc0, bi0_adj, b0_0);
            dequant_8b_row_k16(q_n1[ks * 2u + 0u], sc1, bi1_adj, b1_0);
            dequant_8b_row_k16(q_n0[ks * 2u + 1u], sc0, bi0_adj, b0_1);
            dequant_8b_row_k16(q_n1[ks * 2u + 1u], sc1, bi1_adj, b1_1);
#pragma unroll
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                uint a0[4], a1[4];
                q4_ldmatrix_x4(a0, sA_cur[ks] + swizzle_c4(mi * 16u + a_row_off, a_c4_off));
                q4_ldmatrix_x4(a1, sA_cur[ks] + swizzle_c4(mi * 16u + a_row_off, 2u + a_c4_off));
                q4_mma_m16n8k16_bf16(c[mi][0], a0, b0_0, c[mi][0]);
                q4_mma_m16n8k16_bf16(c[mi][1], a0, b1_0, c[mi][1]);
                q4_mma_m16n8k16_bf16(c[mi][0], a1, b0_1, c[mi][0]);
                q4_mma_m16n8k16_bf16(c[mi][1], a1, b1_1, c[mi][1]);
            }
        }
    }
}

template <int BITS, uint M_TILES>
__device__ __forceinline__ void marlin_smem_mma_k64_2n(
    const uint4 (&sA_cur)[2][M_TILES * 16u * 4u],
    const uint4* sW0,
    const uint* sSB0,
    bool valid0,
    const uint4* sW1,
    const uint* sSB1,
    bool valid1,
    uint lane,
    uint a_row_off,
    uint a_c4_off,
    float (&c0)[M_TILES][2][4],
    float (&c1)[M_TILES][2][4]
) {
    static_assert(BITS == 4, "marlin_smem_mma_k64_2n currently targets 4-bit weights");
    const uint gid = lane >> 2;
    uint sc0_0 = 0u, bi0_0 = 0u, sc0_1 = 0u, bi0_1 = 0u;
    uint sc1_0 = 0u, bi1_0 = 0u, sc1_1 = 0u, bi1_1 = 0u;
    uint qw0[4] = {0u, 0u, 0u, 0u};
    uint qw1[4] = {0u, 0u, 0u, 0u};
    if (valid0) {
        const uint sb0 = sSB0[gid];
        const uint sb1 = sSB0[8u + gid];
        sc0_0 = (sb0 & 0x0000FFFFu) | (sb0 << 16);
        bi0_0 = (sb0 & 0xFFFF0000u) | (sb0 >> 16);
        sc0_1 = (sb1 & 0x0000FFFFu) | (sb1 << 16);
        bi0_1 = (sb1 & 0xFFFF0000u) | (sb1 >> 16);
        const uint4 q0 = sW0[lane];
        qw0[0] = q0.x; qw0[1] = q0.y; qw0[2] = q0.z; qw0[3] = q0.w;
    }
    if (valid1) {
        const uint sb0 = sSB1[gid];
        const uint sb1 = sSB1[8u + gid];
        sc1_0 = (sb0 & 0x0000FFFFu) | (sb0 << 16);
        bi1_0 = (sb0 & 0xFFFF0000u) | (sb0 >> 16);
        sc1_1 = (sb1 & 0x0000FFFFu) | (sb1 << 16);
        bi1_1 = (sb1 & 0xFFFF0000u) | (sb1 >> 16);
        const uint4 q1 = sW1[lane];
        qw1[0] = q1.x; qw1[1] = q1.y; qw1[2] = q1.z; qw1[3] = q1.w;
    }
#pragma unroll
    for (uint ks = 0u; ks < 2u; ++ks) {
        uint a0[M_TILES][4];
        uint a1[M_TILES][4];
#pragma unroll
        for (uint mi = 0u; mi < M_TILES; ++mi) {
            q4_ldmatrix_x4(a0[mi], sA_cur[ks] + swizzle_c4(mi * 16u + a_row_off, a_c4_off));
            q4_ldmatrix_x4(a1[mi], sA_cur[ks] + swizzle_c4(mi * 16u + a_row_off, 2u + a_c4_off));
        }
        if (valid0) {
            uint b0_0[2], b1_0[2], b0_1[2], b1_1[2];
            dequant_4b_k16(qw0[ks * 2u + 0u], sc0_0, bi0_0, sc0_1, bi0_1, b0_0, b1_0);
            dequant_4b_k16(qw0[ks * 2u + 1u], sc0_0, bi0_0, sc0_1, bi0_1, b0_1, b1_1);
#pragma unroll
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                q4_mma_m16n8k16_bf16(c0[mi][0], a0[mi], b0_0, c0[mi][0]);
                q4_mma_m16n8k16_bf16(c0[mi][1], a0[mi], b1_0, c0[mi][1]);
                q4_mma_m16n8k16_bf16(c0[mi][0], a1[mi], b0_1, c0[mi][0]);
                q4_mma_m16n8k16_bf16(c0[mi][1], a1[mi], b1_1, c0[mi][1]);
            }
        }
        if (valid1) {
            uint b0_0[2], b1_0[2], b0_1[2], b1_1[2];
            dequant_4b_k16(qw1[ks * 2u + 0u], sc1_0, bi1_0, sc1_1, bi1_1, b0_0, b1_0);
            dequant_4b_k16(qw1[ks * 2u + 1u], sc1_0, bi1_0, sc1_1, bi1_1, b0_1, b1_1);
#pragma unroll
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                q4_mma_m16n8k16_bf16(c1[mi][0], a0[mi], b0_0, c1[mi][0]);
                q4_mma_m16n8k16_bf16(c1[mi][1], a0[mi], b1_0, c1[mi][1]);
                q4_mma_m16n8k16_bf16(c1[mi][0], a1[mi], b0_1, c1[mi][0]);
                q4_mma_m16n8k16_bf16(c1[mi][1], a1[mi], b1_1, c1[mi][1]);
            }
        }
    }
}

// -----------------------------------------------------------------------------------------------
// 3. Dense 3-Stage cp.async Marlin GEMM (BN=64, BK=64, BM in {16, 32}, deterministic Split-K)
// -----------------------------------------------------------------------------------------------

template <int BITS, uint BM, bool FUSED_SWIGLU = false>
__device__ __forceinline__ void qmm_marlin_impl(
    const bfloat* __restrict__ x,
    const uint4* __restrict__ w_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ y,
    float* __restrict__ partial,
    uint* __restrict__ done,
    const MarlinGemmParams& p,
    uint3 tgid
) {
    constexpr uint STAGES = 3u;
    constexpr uint BN = FUSED_SWIGLU ? 32u : 64u;
    constexpr uint BK = 64u;
    constexpr uint M_TILES = BM / 16u;
    constexpr uint W_STRIDE_U4 = (BITS == 4) ? 32u : 64u;

    __shared__ uint4 sA[STAGES][2][BM * 4u];
    __shared__ uint4 sW[STAGES][4u][W_STRIDE_U4];
    __shared__ __align__(16) uint sSB[STAGES][4u][16u];
    __shared__ uint s_is_last;

    const uint m_tile = FUSED_SWIGLU ? tgid.y : tgid.x;
    const uint n_tile = FUSED_SWIGLU ? tgid.x : tgid.y;
    const uint m_block = m_tile * BM;
    const uint n_block = n_tile * BN;
    if (m_block >= p.M || n_block >= p.N) {
        return;
    }

    const uint K = p.K;
    const uint k_tiles = K >> 6;
    const uint split_k = p.split_k;
    const uint kt_per_split = (k_tiles + split_k - 1u) / split_k;
    const uint kt_start = tgid.z * kt_per_split;
    const uint kt_end = min(kt_start + kt_per_split, k_tiles);
    const uint kt_len = (kt_end > kt_start) ? (kt_end - kt_start) : 0u;

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint tid = sg_id * 32u + lane;

    const uint a_r0 = tid >> 3;
    const uint a_c8 = tid & 7u;
    const uint a_ks = a_c8 >> 2;
    const uint a_c4 = a_c8 & 3u;

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off = mat >> 1;

    const uint n_tile_warp = n_tile * 4u + sg_id;
    const uint n_tiles_total = FUSED_SWIGLU ? ((p.N + 7u) >> 3) : ((p.N + 15u) >> 4);
    const bool warp_valid = n_tile_warp < n_tiles_total;
    const size_t warp_tile_base =
        static_cast<size_t>(warp_valid ? n_tile_warp : 0u) * static_cast<size_t>(k_tiles);

    const bool x_aligned16 = ((reinterpret_cast<size_t>(x) & 15u) == 0u);
    const bool y_aligned4 = ((p.N & 1u) == 0u) && ((reinterpret_cast<size_t>(y) & 3u) == 0u);

    float c[M_TILES][2][4];
#pragma unroll
    for (uint mi = 0u; mi < M_TILES; ++mi) {
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            c[mi][ni][0] = 0.0f;
            c[mi][ni][1] = 0.0f;
            c[mi][ni][2] = 0.0f;
            c[mi][ni][3] = 0.0f;
        }
    }

    auto issue_stage = [&](uint stage, uint kt) {
        const uint gk_a = kt * BK + (a_c8 << 3);
        if (x_aligned16) {
#pragma unroll
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                const uint ar = mi * 16u + a_r0;
                const uint gm = m_block + ar;
                const bool pred = (gm < p.M);
                const bfloat* src = pred ? (x + static_cast<size_t>(gm) * static_cast<size_t>(K) + gk_a) : x;
                q4_cp_async_16(&sA[stage][a_ks][swizzle_c4(ar, a_c4)], src, pred);
            }
        } else {
#pragma unroll
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                const uint ar = mi * 16u + a_r0;
                const uint gm = m_block + ar;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (gm < p.M) {
                    const uint* up = reinterpret_cast<const uint*>(x + static_cast<size_t>(gm) * static_cast<size_t>(K) + gk_a);
                    v = make_uint4(up[0], up[1], up[2], up[3]);
                }
                sA[stage][a_ks][swizzle_c4(ar, a_c4)] = v;
            }
        }
        const size_t tile_idx = warp_tile_base + static_cast<size_t>(kt);
        cp_async_compressed_w_sb<BITS>(
            sW[stage][sg_id],
            sSB[stage][sg_id],
            w_marlin + tile_idx * W_STRIDE_U4,
            sb_marlin + tile_idx * 16u,
            lane,
            warp_valid
        );
        q4_cp_async_commit();
    };

    if (kt_len > 0u) {
        const uint pre = min(kt_len, STAGES - 1u);
#pragma unroll
        for (uint i = 0u; i < STAGES - 1u; ++i) {
            if (i < pre) {
                issue_stage(i, kt_start + i);
            }
        }
        for (uint step = 0u; step < kt_len; ++step) {
            const uint cur = step % STAGES;
            if (step + 1u < kt_len) {
                q4_cp_async_wait1();
            } else {
                q4_cp_async_wait0();
            }
            threadgroup_barrier_all();

            if (step + (STAGES - 1u) < kt_len) {
                issue_stage((step + (STAGES - 1u)) % STAGES, kt_start + step + (STAGES - 1u));
            }
            if (warp_valid) {
                marlin_smem_mma_k64<BITS, M_TILES>(
                    sA[cur], sW[cur][sg_id], sSB[cur][sg_id], lane, a_row_off, a_c4_off, c);
            }
        }
    }

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;

    auto store_pair = [&](uint r_local, uint col_local, float v0, float v1) {
        const uint gm = m_block + r_local;
        const uint gn = n_block + col_local;
        if (gm >= p.M || gn >= p.N) {
            return;
        }
        bfloat* dst = y + static_cast<size_t>(gm) * static_cast<size_t>(p.N) + gn;
        if (gn + 1u < p.N) {
            const uint packed = q4_f32x2_to_bf16x2(v0, v1);
            if (y_aligned4) {
                *reinterpret_cast<uint*>(dst) = packed;
            } else {
                dst[0].bits = static_cast<ushort>(packed & 0xffffu);
                dst[1].bits = static_cast<ushort>(packed >> 16);
            }
        } else {
            dst[0] = bfloat(v0);
        }
    };

    if constexpr (!FUSED_SWIGLU) {
        const uint warp_n = sg_id * 16u;
        if (BM > 32u || split_k == 1u) {
#pragma unroll
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                const uint r0 = mi * 16u + gid;
                const uint r1 = r0 + 8u;
#pragma unroll
                for (uint ni = 0u; ni < 2u; ++ni) {
                    const uint col_local = warp_n + ni * 8u + tid4 * 2u;
                    store_pair(r0, col_local, c[mi][ni][0], c[mi][ni][1]);
                    store_pair(r1, col_local, c[mi][ni][2], c[mi][ni][3]);
                }
            }
            return;
        }
        if constexpr (BM <= 32u) {
            constexpr uint ELEMS = BM * BN;
            const uint grid_n = (p.N + BN - 1u) / BN;
            const uint tile_id = m_tile * grid_n + n_tile;
            const size_t split_base = (static_cast<size_t>(tile_id) * static_cast<size_t>(split_k) + static_cast<size_t>(tgid.z)) *
                                      static_cast<size_t>(ELEMS);
#pragma unroll
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                const uint r0 = mi * 16u + gid;
                const uint r1 = r0 + 8u;
#pragma unroll
                for (uint ni = 0u; ni < 2u; ++ni) {
                    const uint col_local = warp_n + ni * 8u + tid4 * 2u;
                    *reinterpret_cast<float2*>(partial + split_base + r0 * BN + col_local) =
                        make_float2(c[mi][ni][0], c[mi][ni][1]);
                    *reinterpret_cast<float2*>(partial + split_base + r1 * BN + col_local) =
                        make_float2(c[mi][ni][2], c[mi][ni][3]);
                }
            }
            threadgroup_barrier_all();
            __threadfence();

            if (tid == 0u) {
                const uint prev = atomicAdd(done + tile_id, 1u);
                const uint last = (prev == split_k - 1u) ? 1u : 0u;
                s_is_last = last;
                if (last != 0u) done[tile_id] = 0u;
            }
            threadgroup_barrier_all();

            if (s_is_last != 0u) {
                const size_t tile_base = static_cast<size_t>(tile_id) * static_cast<size_t>(split_k) * static_cast<size_t>(ELEMS);
#pragma unroll
                for (uint mi = 0u; mi < M_TILES; ++mi) {
                    const uint r0 = mi * 16u + gid;
                    const uint r1 = r0 + 8u;
#pragma unroll
                    for (uint ni = 0u; ni < 2u; ++ni) {
                        const uint col_local = warp_n + ni * 8u + tid4 * 2u;
                        float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
                        for (uint sp = 0u; sp < split_k; ++sp) {
                            const size_t base = tile_base + static_cast<size_t>(sp) * static_cast<size_t>(ELEMS);
                            const float2 v0 = marlin_ldcg_f32x2(partial + base + r0 * BN + col_local);
                            const float2 v1 = marlin_ldcg_f32x2(partial + base + r1 * BN + col_local);
                            s00 += v0.x; s01 += v0.y; s10 += v1.x; s11 += v1.y;
                        }
                        store_pair(r0, col_local, s00, s01);
                        store_pair(r1, col_local, s10, s11);
                    }
                }
            }
        }
    } else {
        const uint col_local = sg_id * 8u + tid4 * 2u;
        if (split_k == 1u) {
#pragma unroll
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                const uint r0 = mi * 16u + gid;
                const uint r1 = r0 + 8u;
                store_pair(r0, col_local, q4_silu(c[mi][0][0]) * c[mi][1][0], q4_silu(c[mi][0][1]) * c[mi][1][1]);
                store_pair(r1, col_local, q4_silu(c[mi][0][2]) * c[mi][1][2], q4_silu(c[mi][0][3]) * c[mi][1][3]);
            }
            return;
        }
        constexpr uint HALF_ELEMS = BM * BN;
        constexpr uint ELEMS = HALF_ELEMS * 2u;
        const uint grid_x = (p.N + BN - 1u) / BN;
        const uint tile_id = m_tile * grid_x + n_tile;
        const size_t split_base = (static_cast<size_t>(tile_id) * static_cast<size_t>(split_k) + static_cast<size_t>(tgid.z)) *
                                  static_cast<size_t>(ELEMS);
#pragma unroll
        for (uint mi = 0u; mi < M_TILES; ++mi) {
            const uint r0 = mi * 16u + gid;
            const uint r1 = r0 + 8u;
            *reinterpret_cast<float2*>(partial + split_base + r0 * BN + col_local) =
                make_float2(c[mi][0][0], c[mi][0][1]);
            *reinterpret_cast<float2*>(partial + split_base + r1 * BN + col_local) =
                make_float2(c[mi][0][2], c[mi][0][3]);
            *reinterpret_cast<float2*>(partial + split_base + HALF_ELEMS + r0 * BN + col_local) =
                make_float2(c[mi][1][0], c[mi][1][1]);
            *reinterpret_cast<float2*>(partial + split_base + HALF_ELEMS + r1 * BN + col_local) =
                make_float2(c[mi][1][2], c[mi][1][3]);
        }
        threadgroup_barrier_all();
        __threadfence();

        if (tid == 0u) {
            const uint prev = atomicAdd(done + tile_id, 1u);
            const uint last = (prev == split_k - 1u) ? 1u : 0u;
            s_is_last = last;
            if (last != 0u) done[tile_id] = 0u;
        }
        threadgroup_barrier_all();

        if (s_is_last != 0u) {
            const size_t tile_base = static_cast<size_t>(tile_id) * static_cast<size_t>(split_k) * static_cast<size_t>(ELEMS);
#pragma unroll
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                const uint r0 = mi * 16u + gid;
                const uint r1 = r0 + 8u;
                float g00 = 0.0f, g01 = 0.0f, g10 = 0.0f, g11 = 0.0f;
                float u00 = 0.0f, u01 = 0.0f, u10 = 0.0f, u11 = 0.0f;
                for (uint sp = 0u; sp < split_k; ++sp) {
                    const size_t base = tile_base + static_cast<size_t>(sp) * static_cast<size_t>(ELEMS);
                    const float2 vg0 = marlin_ldcg_f32x2(partial + base + r0 * BN + col_local);
                    const float2 vg1 = marlin_ldcg_f32x2(partial + base + r1 * BN + col_local);
                    const float2 vu0 = marlin_ldcg_f32x2(partial + base + HALF_ELEMS + r0 * BN + col_local);
                    const float2 vu1 = marlin_ldcg_f32x2(partial + base + HALF_ELEMS + r1 * BN + col_local);
                    g00 += vg0.x; g01 += vg0.y; g10 += vg1.x; g11 += vg1.y;
                    u00 += vu0.x; u01 += vu0.y; u10 += vu1.x; u11 += vu1.y;
                }
                store_pair(r0, col_local, q4_silu(g00) * u00, q4_silu(g01) * u01);
                store_pair(r1, col_local, q4_silu(g10) * u10, q4_silu(g11) * u11);
            }
        }
    }
}

// -----------------------------------------------------------------------------------------------
// 5. Fused HC scale_silu + Marlin up_proj + post_mix + inject (128 blocks, 3-stage cp.async W)
// -----------------------------------------------------------------------------------------------

template <int BITS, uint BM>
__device__ __forceinline__ void hc_up_post_mix_marlin_impl(
    const bfloat* __restrict__ down,
    const bfloat* __restrict__ normed,
    const uint4* __restrict__ up_marlin,
    const uint* __restrict__ up_sb,
    bfloat* __restrict__ mixed_out,
    bfloat* __restrict__ inject_out,
    const MarlinHcUpParams& p,
    uint3 tgid
) {
    constexpr uint STAGES = 3u;
    constexpr uint BK = 64u;
    constexpr uint M_TILES = BM / 16u;
    constexpr uint W_STRIDE_U4 = (BITS == 4) ? 32u : 64u;

    // Union `s_mix` with the K-loop staging buffers (`sA/sW/sSB` are dead after the K-loop!)
    // cutting SMEM from 36 KiB -> 20 KiB (BM=16 -> 12 KiB) for full occupancy and zero wave tails!
    union HcUpSmem {
        struct {
            uint4 sA[4u][2][BM * 4u];
            uint4 sW[STAGES][4u][W_STRIDE_U4];
            uint sSB[STAGES][4u][16u];
        } pipe;
        float s_mix[4u][BM * 16u];
    };
    __shared__ __align__(16) HcUpSmem smem;
    auto& sA = smem.pipe.sA;
    auto& sW = smem.pipe.sW;
    auto& sSB = smem.pipe.sSB;
    auto& s_mix = smem.s_mix;

    const uint d_block = tgid.x * 16u;
    const uint m_block = tgid.y * BM;
    if (d_block >= p.D || m_block >= p.S) {
        return;
    }

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();  // 0..3 = HC stream c!
    const uint tid = sg_id * 32u + lane;
    const float inv_hc = 1.0f / static_cast<float>(p.HC);

    const uint K = p.lowrank;
    const uint k_tiles = K >> 6;
    const uint n_tile_warp = (sg_id * p.D + d_block) >> 4;
    const size_t warp_tile_base = static_cast<size_t>(n_tile_warp) * static_cast<size_t>(k_tiles);

    // Issue cp.async for the first 2 compressed W tiles IMMEDIATELY so DRAM loads overlap with
    // down SiLU staging and inject emission!
    const uint pre = min(k_tiles, STAGES - 1u);
#pragma unroll
    for (uint i = 0u; i < STAGES - 1u; ++i) {
        if (i < pre) {
            const size_t tile_idx = warp_tile_base + static_cast<size_t>(i);
            cp_async_compressed_w_sb<BITS>(
                sW[i][sg_id], sSB[i][sg_id], up_marlin + tile_idx * W_STRIDE_U4, up_sb + tile_idx * 16u, lane, true);
            q4_cp_async_commit();
        }
    }

    if (tgid.x == 0u && p.emit_inject != 0u && tid < BM * p.HC) {
        const uint r = tid / p.HC;
        const uint cc = tid - r * p.HC;
        const uint gm = m_block + r;
        if (gm < p.S) {
            const float dv =
                static_cast<float>(down[static_cast<size_t>(gm) * static_cast<size_t>(p.down_dim) + p.lowrank + cc]) *
                inv_hc;
            inject_out[static_cast<size_t>(gm) * static_cast<size_t>(p.HC) + cc] = bfloat(2.0f * q4_sigmoid(dv));
        }
    }

    const uint a_r0 = tid >> 3;
    const uint a_c8 = tid & 7u;
    const uint a_ks = a_c8 >> 2;
    const uint a_c4 = a_c8 & 3u;

    // Stage ALL k_tiles (<= 4 for lowrank=256) of SiLU(down * inv_hc) once in parallel!
    const uint staged_k_tiles = min(k_tiles, 4u);
    for (uint kt = 0u; kt < staged_k_tiles; ++kt) {
        const uint gk = kt * BK + (a_c8 << 3);
#pragma unroll
        for (uint mi = 0u; mi < M_TILES; ++mi) {
            const uint ar = mi * 16u + a_r0;
            const uint gm = m_block + ar;
            uint4 out_u = make_uint4(0u, 0u, 0u, 0u);
            if (gm < p.S && gk < K) {
                const bfloat* src = down + static_cast<size_t>(gm) * static_cast<size_t>(p.down_dim) + gk;
                const uint2* p2 = reinterpret_cast<const uint2*>(src);
                const uint2 u0 = __ldg(p2);
                const uint2 u1 = __ldg(p2 + 1);
                const uint raw[4] = {u0.x, u0.y, u1.x, u1.y};
                uint res[4];
#pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const float v0 = __uint_as_float(raw[j] << 16) * inv_hc;
                    const float v1 = __uint_as_float(raw[j] & 0xffff0000u) * inv_hc;
                    res[j] = q4_f32x2_to_bf16x2(q4_silu(v0), q4_silu(v1));
                }
                out_u = make_uint4(res[0], res[1], res[2], res[3]);
            }
            sA[kt][a_ks][swizzle_c4(ar, a_c4)] = out_u;
        }
    }

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off = mat >> 1;

    float c[M_TILES][2][4];
#pragma unroll
    for (uint mi = 0u; mi < M_TILES; ++mi) {
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            c[mi][ni][0] = 0.0f;
            c[mi][ni][1] = 0.0f;
            c[mi][ni][2] = 0.0f;
            c[mi][ni][3] = 0.0f;
        }
    }

    // One barrier makes all of sA visible; each warp only waits on its own cp.async W stages!
    threadgroup_barrier_all();

    for (uint kt = 0u; kt < staged_k_tiles; ++kt) {
        const uint cur = kt % STAGES;
        if (kt + 1u < staged_k_tiles) {
            q4_cp_async_wait1();
        } else {
            q4_cp_async_wait0();
        }
        simdgroup_barrier_all();
        if (kt + (STAGES - 1u) < staged_k_tiles) {
            const uint nxt = (kt + (STAGES - 1u)) % STAGES;
            const size_t tile_idx = warp_tile_base + static_cast<size_t>(kt + (STAGES - 1u));
            cp_async_compressed_w_sb<BITS>(
                sW[nxt][sg_id], sSB[nxt][sg_id], up_marlin + tile_idx * W_STRIDE_U4, up_sb + tile_idx * 16u, lane, true);
            q4_cp_async_commit();
        }
        marlin_smem_mma_k64<BITS, M_TILES>(
            sA[kt], sW[cur][sg_id], sSB[cur][sg_id], lane, a_row_off, a_c4_off, c);
    }
    // Ensure all warps finish reading `smem.pipe` before repurposing the union as `smem.s_mix`!
    threadgroup_barrier_all();

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const size_t hc_d = static_cast<size_t>(p.HC) * static_cast<size_t>(p.D);
#pragma unroll
    for (uint mi = 0u; mi < M_TILES; ++mi) {
        const uint r0 = mi * 16u + gid;
        const uint r1 = r0 + 8u;
        const uint gm0 = m_block + r0;
        const uint gm1 = m_block + r1;
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            const uint cc = ni * 8u + tid4 * 2u;
            const uint gd = d_block + cc;
            if (gm0 < p.S && gd + 1u < p.D) {
                const uint n_pair = *reinterpret_cast<const uint*>(
                    normed + static_cast<size_t>(gm0) * hc_d + static_cast<size_t>(sg_id) * static_cast<size_t>(p.D) + gd);
                const float n0 = __uint_as_float(n_pair << 16);
                const float n1 = __uint_as_float(n_pair & 0xffff0000u);
                s_mix[sg_id][r0 * 16u + cc] = q4_sigmoid(c[mi][ni][0]) * n0;
                s_mix[sg_id][r0 * 16u + cc + 1u] = q4_sigmoid(c[mi][ni][1]) * n1;
            }
            if (gm1 < p.S && gd + 1u < p.D) {
                const uint n_pair = *reinterpret_cast<const uint*>(
                    normed + static_cast<size_t>(gm1) * hc_d + static_cast<size_t>(sg_id) * static_cast<size_t>(p.D) + gd);
                const float n0 = __uint_as_float(n_pair << 16);
                const float n1 = __uint_as_float(n_pair & 0xffff0000u);
                s_mix[sg_id][r1 * 16u + cc] = q4_sigmoid(c[mi][ni][2]) * n0;
                s_mix[sg_id][r1 * 16u + cc + 1u] = q4_sigmoid(c[mi][ni][3]) * n1;
            }
        }
    }
    threadgroup_barrier_all();

    const uint out_r_base = tid >> 3;
    const uint out_c2 = (tid & 7u) * 2u;
    const uint gd = d_block + out_c2;
    if (gd + 1u < p.D) {
#pragma unroll
        for (uint mi = 0u; mi < M_TILES; ++mi) {
            const uint r = mi * 16u + out_r_base;
            const uint gm = m_block + r;
            if (gm < p.S) {
                const uint idx0 = r * 16u + out_c2;
                const uint idx1 = idx0 + 1u;
                const float sum0 = (s_mix[0][idx0] + s_mix[1][idx0]) + (s_mix[2][idx0] + s_mix[3][idx0]);
                const float sum1 = (s_mix[0][idx1] + s_mix[1][idx1]) + (s_mix[2][idx1] + s_mix[3][idx1]);
                *reinterpret_cast<uint*>(mixed_out + static_cast<size_t>(gm) * static_cast<size_t>(p.D) + gd) =
                    q4_f32x2_to_bf16x2(sum0 * inv_hc, sum1 * inv_hc);
            }
        }
    }
}

// -----------------------------------------------------------------------------------------------
// 6. Dynamic Non-Empty Task Queue + Persistent 2-Warp 3-Stage cp.async Marlin MoE
// -----------------------------------------------------------------------------------------------

constexpr uint MARLIN_SMALL_TASK_OFF = 1024u;

__device__ __forceinline__ void build_marlin_tasks_impl(
    const int* __restrict__ top_idx,
    uint* __restrict__ expert_offsets,
    uint* __restrict__ sorted_slots,
    uint2* __restrict__ tasks,
    uint* __restrict__ tasks_meta,
    const MarlinMoeParams& p
) {
    constexpr uint CAP = 512u;
    constexpr uint THREADS = 256u;
    __shared__ uint counts[CAP];
    __shared__ uint offsets[CAP];
    __shared__ uint tc_cnt[CAP];
    __shared__ uint tc_off[CAP];
    __shared__ uint sm_cnt[CAP];
    __shared__ uint sm_off[CAP];

    const uint tid = thread_index_in_threadgroup();
    const uint total_slots = p.S * p.top_k;

    for (uint e = tid; e < p.E; e += THREADS) {
        counts[e] = 0u;
    }
    threadgroup_barrier_all();

    for (uint slot = tid; slot < total_slots; slot += THREADS) {
        const uint e = static_cast<uint>(top_idx[slot]);
        if (e < p.E) {
            atomicAdd(&counts[e], 1u);
        }
    }
    threadgroup_barrier_all();

    // 8-warp parallel exclusive prefix sum (`clade:RFC-132` P0):
    //   - High-batch (`S >= 16`): ALL active experts (`c >= 1`) go into the unified TC queue
    //     (`tasks[0..n_tc]`, `tasks_meta[1] = 0`) — eliminates serial small/large wave tails and
    //     unpipelined scalar GEMV launches!
    //   - Low-batch (`S < 16`): keep split-queue (`m_cnt in {1, 2}` -> small GEMV, `>= 3` -> TC)
    //     so B=1..4 stays regression-free.
    const bool unified_tc = (p.S >= 16u);
    __shared__ uint warp_s_sum[8u];
    __shared__ uint warp_tc_sum[8u];
    __shared__ uint warp_sm_sum[8u];
    const uint lane = thread_index_in_simdgroup();
    const uint warp = simdgroup_index_in_threadgroup();
    if (p.E <= 256u) {
        const uint c = (tid < p.E) ? counts[tid] : 0u;
        const uint full = c >> 4;
        const uint rem = c & 15u;
        const uint tc = unified_tc ? (full + ((rem > 0u) ? 1u : 0u)) : (full + ((rem >= 3u) ? 1u : 0u));
        const uint sm = unified_tc ? 0u : ((rem == 1u || rem == 2u) ? 1u : 0u);
        uint ps = c;
        uint pt = tc;
        uint pm = sm;
#pragma unroll
        for (uint off = 1u; off < 32u; off <<= 1) {
            const uint ns = __shfl_up_sync(0xffffffffu, ps, off);
            const uint nt = __shfl_up_sync(0xffffffffu, pt, off);
            const uint nm = __shfl_up_sync(0xffffffffu, pm, off);
            if (lane >= off) {
                ps += ns;
                pt += nt;
                pm += nm;
            }
        }
        if (lane == 31u) {
            warp_s_sum[warp] = ps;
            warp_tc_sum[warp] = pt;
            warp_sm_sum[warp] = pm;
        }
        threadgroup_barrier_all();
        if (warp == 0u) {
            uint ws = (lane < 8u) ? warp_s_sum[lane] : 0u;
            uint wt = (lane < 8u) ? warp_tc_sum[lane] : 0u;
            uint wm = (lane < 8u) ? warp_sm_sum[lane] : 0u;
#pragma unroll
            for (uint off = 1u; off < 8u; off <<= 1) {
                const uint ns = __shfl_up_sync(0xffffffffu, ws, off);
                const uint nt = __shfl_up_sync(0xffffffffu, wt, off);
                const uint nm = __shfl_up_sync(0xffffffffu, wm, off);
                if (lane >= off) {
                    ws += ns;
                    wt += nt;
                    wm += nm;
                }
            }
            if (lane < 8u) {
                warp_s_sum[lane] = ws;
                warp_tc_sum[lane] = wt;
                warp_sm_sum[lane] = wm;
            }
            if (lane == 7u) {
                expert_offsets[p.E] = ws;
                tasks_meta[0] = wt;
                tasks_meta[1] = wm;
            }
        }
        threadgroup_barrier_all();
        const uint base_s = (warp > 0u) ? warp_s_sum[warp - 1u] : 0u;
        const uint base_t = (warp > 0u) ? warp_tc_sum[warp - 1u] : 0u;
        const uint base_m = (warp > 0u) ? warp_sm_sum[warp - 1u] : 0u;
        if (tid < p.E) {
            const uint ex_s = base_s + ps - c;
            offsets[tid] = ex_s;
            expert_offsets[tid] = ex_s;
            tc_cnt[tid] = tc;
            tc_off[tid] = base_t + pt - tc;
            sm_cnt[tid] = sm;
            sm_off[tid] = base_m + pm - sm;
        }
    } else if (tid == 0u) {
        uint running_s = 0u;
        uint running_t = 0u;
        uint running_m = 0u;
        for (uint e = 0u; e < p.E; ++e) {
            const uint c = counts[e];
            offsets[e] = running_s;
            expert_offsets[e] = running_s;
            running_s += c;
            const uint full = c >> 4;
            const uint rem = c & 15u;
            const uint tc = unified_tc ? (full + ((rem > 0u) ? 1u : 0u)) : (full + ((rem >= 3u) ? 1u : 0u));
            const uint sm = unified_tc ? 0u : ((rem == 1u || rem == 2u) ? 1u : 0u);
            tc_cnt[e] = tc;
            tc_off[e] = running_t;
            running_t += tc;
            sm_cnt[e] = sm;
            sm_off[e] = running_m;
            running_m += sm;
        }
        expert_offsets[p.E] = running_s;
        tasks_meta[0] = running_t;
        tasks_meta[1] = running_m;
    }
    threadgroup_barrier_all();

    for (uint slot = tid; slot < total_slots; slot += THREADS) {
        const uint e = static_cast<uint>(top_idx[slot]);
        if (e < p.E) {
            const uint pos = atomicAdd(&offsets[e], 1u);
            sorted_slots[pos] = slot;
        }
    }

    for (uint e = tid; e < p.E; e += THREADS) {
        const uint c = counts[e];
        if (c != 0u) {
            const uint base_s = expert_offsets[e];
            const uint tc = tc_cnt[e];
            const uint base_t = tc_off[e];
            for (uint j = 0u; j < tc; ++j) {
                const uint m_start = base_s + j * 16u;
                const uint m_cnt = min(16u, c - j * 16u);
                tasks[base_t + j] = make_uint2(e, (m_start << 16) | m_cnt);
            }
            if (sm_cnt[e] != 0u) {
                const uint m_start = base_s + tc * 16u;
                const uint m_cnt = c - tc * 16u;
                tasks[MARLIN_SMALL_TASK_OFF + sm_off[e]] = make_uint2(e, (m_start << 16) | m_cnt);
            }
        }
    }
}

// Persistent 4-warp (128-thread) 3-stage cp.async Marlin MoE Gate+Up+SwiGLU (`clade:RFC-132` P0):
// BN_OUT=64 SwiGLU cols (4 warps x 2 pair_tiles = 16 gate+up pairs/warp -> 2x sA reuse & 2x fewer
// ldmatrix instructions vs BN_OUT=32, 19.6 KiB SMEM -> 6 CTAs/SM = 24 warps/SM, 0 spill!).
__device__ __forceinline__ void moe_marlin_gate_up_swiglu_4b_impl(
    const bfloat* __restrict__ x,
    const uint* __restrict__ sorted_slots,
    const uint2* __restrict__ tasks,
    const uint* __restrict__ tasks_meta,
    const uint4* __restrict__ gu_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ inter_out,
    const MarlinMoeParams& p,
    uint tgid_x
) {
    constexpr uint STAGES = 3u;
    constexpr uint BN_OUT = 64u;
    constexpr uint BK = 64u;
    __shared__ uint4 sA[STAGES][2][16u * 4u];             // 6 KiB (shared by all 4 warps x 2 tiles!)
    __shared__ uint4 sW[STAGES][4u][2u][32u];             // 12 KiB
    __shared__ __align__(16) uint sSB[STAGES][4u][2u][16u];  // 1.5 KiB
    __shared__ uint s_slots[16u];
    __shared__ uint s_toks[16u];

    const uint num_tasks = tasks_meta[0];
    const uint n_blocks = (p.I + BN_OUT - 1u) / BN_OUT;
    const uint total_work = num_tasks * n_blocks;
    if (tgid_x >= total_work) {
        return;
    }

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();  // 0..3
    const uint tid = sg_id * 32u + lane;                  // 0..127

    const uint a_r = tid >> 3;       // 0..15
    const uint a_c8 = tid & 7u;      // 0..7
    const uint a_ks = a_c8 >> 2;
    const uint a_c4 = a_c8 & 3u;

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off = mat >> 1;

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint K = p.D;
    const uint k_tiles = K >> 6;
    const uint pair_per_expert = (p.I + 7u) >> 3;
    const bool x_aligned16 = ((reinterpret_cast<size_t>(x) & 15u) == 0u);
    const bool out_aligned4 = ((p.I & 1u) == 0u) && ((reinterpret_cast<size_t>(inter_out) & 3u) == 0u);

    for (uint wid = tgid_x; wid < total_work; wid += p.grid_x) {
        const uint task_idx = (n_blocks == 8u) ? (wid >> 3) : (wid / n_blocks);
        const uint n_blk = (n_blocks == 8u) ? (wid & 7u) : (wid - task_idx * n_blocks);
        const uint2 tk = tasks[task_idx];
        const uint expert = tk.x;
        const uint m_start = tk.y >> 16;
        const uint m_cnt = tk.y & 0xFFFFu;

        if (tid < m_cnt) {
            const uint slot = sorted_slots[m_start + tid];
            s_slots[tid] = slot;
            s_toks[tid] = slot / p.top_k;
        }
        threadgroup_barrier_all();

        const uint pair_warp0 = n_blk * 8u + sg_id * 2u;
        const uint pair_warp1 = pair_warp0 + 1u;
        const bool valid0 = pair_warp0 < pair_per_expert;
        const bool valid1 = pair_warp1 < pair_per_expert;
        const size_t expert_tile_base = static_cast<size_t>(expert) * static_cast<size_t>(pair_per_expert);
        const size_t warp_tile_base0 =
            (expert_tile_base + static_cast<size_t>(valid0 ? pair_warp0 : 0u)) * static_cast<size_t>(k_tiles);
        const size_t warp_tile_base1 =
            (expert_tile_base + static_cast<size_t>(valid1 ? pair_warp1 : 0u)) * static_cast<size_t>(k_tiles);

        const bfloat* a_ptr =
            (a_r < m_cnt) ? (x + static_cast<size_t>(s_toks[a_r]) * static_cast<size_t>(K)) : nullptr;

        float c0[1][2][4] = {{{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}}};
        float c1[1][2][4] = {{{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}}};

        auto issue_stage = [&](uint stage, uint kt) {
            const uint gk_a = kt * BK + (a_c8 << 3);
            if (a_r < 8u || m_cnt > 8u) {
                if (x_aligned16) {
                    const bool pred = (a_ptr != nullptr);
                    q4_cp_async_16(&sA[stage][a_ks][swizzle_c4(a_r, a_c4)], pred ? (a_ptr + gk_a) : x, pred);
                } else {
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (a_ptr != nullptr) {
                        const uint* up = reinterpret_cast<const uint*>(a_ptr + gk_a);
                        v = make_uint4(up[0], up[1], up[2], up[3]);
                    }
                    sA[stage][a_ks][swizzle_c4(a_r, a_c4)] = v;
                }
            }
            const size_t ti0 = warp_tile_base0 + static_cast<size_t>(kt);
            const size_t ti1 = warp_tile_base1 + static_cast<size_t>(kt);
            cp_async_compressed_w_sb<4>(
                sW[stage][sg_id][0], sSB[stage][sg_id][0], gu_marlin + ti0 * 32u, sb_marlin + ti0 * 16u, lane, valid0);
            cp_async_compressed_w_sb<4>(
                sW[stage][sg_id][1], sSB[stage][sg_id][1], gu_marlin + ti1 * 32u, sb_marlin + ti1 * 16u, lane, valid1);
            q4_cp_async_commit();
        };

        const uint pre = min(k_tiles, STAGES - 1u);
#pragma unroll
        for (uint i = 0u; i < STAGES - 1u; ++i) {
            if (i < pre) {
                issue_stage(i, i);
            }
        }

        for (uint kt = 0u; kt < k_tiles; ++kt) {
            const uint cur = kt % STAGES;
            if (kt + 1u < k_tiles) {
                q4_cp_async_wait1();
            } else {
                q4_cp_async_wait0();
            }
            threadgroup_barrier_all();

            if (kt + (STAGES - 1u) < k_tiles) {
                issue_stage((kt + (STAGES - 1u)) % STAGES, kt + (STAGES - 1u));
            }
            marlin_smem_mma_k64_2n<4, 1u>(
                sA[cur],
                sW[cur][sg_id][0], sSB[cur][sg_id][0], valid0,
                sW[cur][sg_id][1], sSB[cur][sg_id][1], valid1,
                lane, a_row_off, a_c4_off, c0, c1);
        }

        const uint r0 = gid;
        const uint r1 = gid + 8u;
        auto store_tile = [&](uint pair_w, const float (&ct)[1][2][4]) {
            const uint gn = pair_w * 8u + tid4 * 2u;
            if (gn >= p.I) return;
            if (r0 < m_cnt) {
                const float o0 = q4_silu(ct[0][0][0]) * ct[0][1][0];
                const float o1 = q4_silu(ct[0][0][1]) * ct[0][1][1];
                bfloat* dst = inter_out + static_cast<size_t>(s_slots[r0]) * static_cast<size_t>(p.I) + gn;
                if (gn + 1u < p.I) {
                    const uint packed = q4_f32x2_to_bf16x2(o0, o1);
                    if (out_aligned4) *reinterpret_cast<uint*>(dst) = packed;
                    else { dst[0].bits = static_cast<ushort>(packed & 0xffffu); dst[1].bits = static_cast<ushort>(packed >> 16); }
                } else {
                    dst[0] = bfloat(o0);
                }
            }
            if (r1 < m_cnt) {
                const float o0 = q4_silu(ct[0][0][2]) * ct[0][1][2];
                const float o1 = q4_silu(ct[0][0][3]) * ct[0][1][3];
                bfloat* dst = inter_out + static_cast<size_t>(s_slots[r1]) * static_cast<size_t>(p.I) + gn;
                if (gn + 1u < p.I) {
                    const uint packed = q4_f32x2_to_bf16x2(o0, o1);
                    if (out_aligned4) *reinterpret_cast<uint*>(dst) = packed;
                    else { dst[0].bits = static_cast<ushort>(packed & 0xffffu); dst[1].bits = static_cast<ushort>(packed >> 16); }
                } else {
                    dst[0] = bfloat(o0);
                }
            }
        };
        if (valid0) store_tile(pair_warp0, c0);
        if (valid1) store_tile(pair_warp1, c1);
        threadgroup_barrier_all();
    }
}

// Persistent 4-warp (128-thread) 3-stage cp.async Marlin MoE Down (`clade:RFC-132` P0):
// BN=128 (4 warps x 2 n_tiles = 32 cols/warp -> 2x sA reuse & 2x fewer ldmatrix instructions),
// writing contiguous L2-hot BF16 `expert_out[slot, D]` with ZERO global FP32 atomicAdd!
__device__ __forceinline__ void moe_marlin_down_4b_impl(
    const bfloat* __restrict__ inter,
    const uint* __restrict__ sorted_slots,
    const float* __restrict__ top_weights,
    const uint2* __restrict__ tasks,
    const uint* __restrict__ tasks_meta,
    const uint4* __restrict__ down_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ expert_out,
    const MarlinMoeParams& p,
    uint tgid_x
) {
    constexpr uint STAGES = 3u;
    constexpr uint BN = 128u;
    constexpr uint BK = 64u;
    __shared__ uint4 sA[STAGES][2][16u * 4u];               // 6 KiB
    __shared__ uint4 sW[STAGES][4u][2u][32u];               // 12 KiB
    __shared__ __align__(16) uint sSB[STAGES][4u][2u][16u]; // 1.5 KiB
    __shared__ uint s_slots[16u];
    __shared__ float s_w[16u];

    const uint num_tasks = tasks_meta[0];
    const uint n_blocks = (p.D + BN - 1u) / BN;
    const uint total_work = num_tasks * n_blocks;
    if (tgid_x >= total_work) {
        return;
    }

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint tid = sg_id * 32u + lane;

    const uint a_r = tid >> 3;
    const uint a_c8 = tid & 7u;
    const uint a_ks = a_c8 >> 2;
    const uint a_c4 = a_c8 & 3u;

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off = mat >> 1;

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint K = p.I;
    const uint k_tiles = K >> 6;
    const uint n_tiles_expert = (p.D + 15u) >> 4;
    const bool inter_aligned16 = ((reinterpret_cast<size_t>(inter) & 15u) == 0u);
    const bool out_aligned4 = ((p.D & 1u) == 0u) && ((reinterpret_cast<size_t>(expert_out) & 3u) == 0u);

    for (uint wid = tgid_x; wid < total_work; wid += p.grid_x) {
        const uint task_idx = (n_blocks == 16u) ? (wid >> 4) : (wid / n_blocks);
        const uint n_blk = (n_blocks == 16u) ? (wid & 15u) : (wid - task_idx * n_blocks);
        const uint2 tk = tasks[task_idx];
        const uint expert = tk.x;
        const uint m_start = tk.y >> 16;
        const uint m_cnt = tk.y & 0xFFFFu;

        if (tid < m_cnt) {
            const uint slot = sorted_slots[m_start + tid];
            s_slots[tid] = slot;
            s_w[tid] = top_weights[slot];
        }
        threadgroup_barrier_all();

        const uint n_tile_warp0 = n_blk * 8u + sg_id * 2u;
        const uint n_tile_warp1 = n_tile_warp0 + 1u;
        const bool valid0 = n_tile_warp0 < n_tiles_expert;
        const bool valid1 = n_tile_warp1 < n_tiles_expert;
        const size_t expert_tile_base = static_cast<size_t>(expert) * static_cast<size_t>(n_tiles_expert);
        const size_t warp_tile_base0 =
            (expert_tile_base + static_cast<size_t>(valid0 ? n_tile_warp0 : 0u)) * static_cast<size_t>(k_tiles);
        const size_t warp_tile_base1 =
            (expert_tile_base + static_cast<size_t>(valid1 ? n_tile_warp1 : 0u)) * static_cast<size_t>(k_tiles);

        const bfloat* a_ptr =
            (a_r < m_cnt) ? (inter + static_cast<size_t>(s_slots[a_r]) * static_cast<size_t>(K)) : nullptr;

        float c0[1][2][4] = {{{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}}};
        float c1[1][2][4] = {{{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}}};

        auto issue_stage = [&](uint stage, uint kt) {
            const uint gk_a = kt * BK + (a_c8 << 3);
            if (a_r < 8u || m_cnt > 8u) {
                if (inter_aligned16) {
                    const bool pred = (a_ptr != nullptr);
                    q4_cp_async_16(&sA[stage][a_ks][swizzle_c4(a_r, a_c4)], pred ? (a_ptr + gk_a) : inter, pred);
                } else {
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (a_ptr != nullptr) {
                        const uint* up = reinterpret_cast<const uint*>(a_ptr + gk_a);
                        v = make_uint4(up[0], up[1], up[2], up[3]);
                    }
                    sA[stage][a_ks][swizzle_c4(a_r, a_c4)] = v;
                }
            }
            const size_t ti0 = warp_tile_base0 + static_cast<size_t>(kt);
            const size_t ti1 = warp_tile_base1 + static_cast<size_t>(kt);
            cp_async_compressed_w_sb<4>(
                sW[stage][sg_id][0], sSB[stage][sg_id][0], down_marlin + ti0 * 32u, sb_marlin + ti0 * 16u, lane, valid0);
            cp_async_compressed_w_sb<4>(
                sW[stage][sg_id][1], sSB[stage][sg_id][1], down_marlin + ti1 * 32u, sb_marlin + ti1 * 16u, lane, valid1);
            q4_cp_async_commit();
        };

        const uint pre = min(k_tiles, STAGES - 1u);
#pragma unroll
        for (uint i = 0u; i < STAGES - 1u; ++i) {
            if (i < pre) {
                issue_stage(i, i);
            }
        }

        for (uint kt = 0u; kt < k_tiles; ++kt) {
            const uint cur = kt % STAGES;
            if (kt + 1u < k_tiles) {
                q4_cp_async_wait1();
            } else {
                q4_cp_async_wait0();
            }
            threadgroup_barrier_all();

            if (kt + (STAGES - 1u) < k_tiles) {
                issue_stage((kt + (STAGES - 1u)) % STAGES, kt + (STAGES - 1u));
            }
            marlin_smem_mma_k64_2n<4, 1u>(
                sA[cur],
                sW[cur][sg_id][0], sSB[cur][sg_id][0], valid0,
                sW[cur][sg_id][1], sSB[cur][sg_id][1], valid1,
                lane, a_row_off, a_c4_off, c0, c1);
        }

        const uint r0 = gid;
        const uint r1 = gid + 8u;
        auto store_tile = [&](uint n_tile_w, const float (&ct)[1][2][4]) {
            const uint warp_n = n_tile_w * 16u;
#pragma unroll
            for (uint ni = 0u; ni < 2u; ++ni) {
                const uint gn = warp_n + ni * 8u + tid4 * 2u;
                if (gn < p.D) {
                    if (r0 < m_cnt) {
                        const float wt0 = s_w[r0];
                        bfloat* dst = expert_out + static_cast<size_t>(s_slots[r0]) * static_cast<size_t>(p.D) + gn;
                        if (gn + 1u < p.D) {
                            const uint packed = q4_f32x2_to_bf16x2(ct[0][ni][0] * wt0, ct[0][ni][1] * wt0);
                            if (out_aligned4) *reinterpret_cast<uint*>(dst) = packed;
                            else { dst[0].bits = static_cast<ushort>(packed & 0xffffu); dst[1].bits = static_cast<ushort>(packed >> 16); }
                        } else {
                            dst[0] = bfloat(ct[0][ni][0] * wt0);
                        }
                    }
                    if (r1 < m_cnt) {
                        const float wt1 = s_w[r1];
                        bfloat* dst = expert_out + static_cast<size_t>(s_slots[r1]) * static_cast<size_t>(p.D) + gn;
                        if (gn + 1u < p.D) {
                            const uint packed = q4_f32x2_to_bf16x2(ct[0][ni][2] * wt1, ct[0][ni][3] * wt1);
                            if (out_aligned4) *reinterpret_cast<uint*>(dst) = packed;
                            else { dst[0].bits = static_cast<ushort>(packed & 0xffffu); dst[1].bits = static_cast<ushort>(packed >> 16); }
                        } else {
                            dst[0] = bfloat(ct[0][ni][2] * wt1);
                        }
                    }
                }
            }
        };
        if (valid0) store_tile(n_tile_warp0, c0);
        if (valid1) store_tile(n_tile_warp1, c1);
        threadgroup_barrier_all();
    }
}

// Persistent 4-warp (128-thread, BN=64, 24 warps/SM) TC Marlin MoE Down writing directly via L2-hot
// FP32 `atomicAdd` into `accum_f32[S, D]` (2x sA reuse + 2x warps/SM vs 2-warp -> saturates HBM2e!).
__device__ __forceinline__ void moe_marlin_down_f32_4b_impl(
    const bfloat* __restrict__ inter,
    const uint* __restrict__ sorted_slots,
    const float* __restrict__ top_weights,
    const uint2* __restrict__ tasks,
    const uint* __restrict__ tasks_meta,
    const uint4* __restrict__ down_marlin,
    const uint* __restrict__ sb_marlin,
    float* __restrict__ accum_f32,
    const MarlinMoeParams& p,
    uint tgid_x
) {
    constexpr uint STAGES = 3u;
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;
    __shared__ uint4 sA[STAGES][2][16u * 4u];             // 6 KiB
    __shared__ uint4 sW[STAGES][4u][32u];                 // 6 KiB
    __shared__ __align__(16) uint sSB[STAGES][4u][16u];   // 768 B
    __shared__ uint s_slots[16u];
    __shared__ uint s_toks[16u];
    __shared__ float s_w[16u];

    const uint num_tasks = tasks_meta[0];
    const uint n_blocks = (p.D + BN - 1u) / BN;
    const uint total_work = num_tasks * n_blocks;
    if (tgid_x >= total_work) {
        return;
    }

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint tid = sg_id * 32u + lane;
    const uint a_r = tid >> 3;
    const uint a_c8 = tid & 7u;
    const uint a_ks = a_c8 >> 2;
    const uint a_c4 = a_c8 & 3u;
    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off = mat >> 1;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint K = p.I;
    const uint k_tiles = K >> 6;
    const uint n_tiles_expert = (p.D + 15u) >> 4;
    const bool inter_aligned16 = ((reinterpret_cast<size_t>(inter) & 15u) == 0u);

    for (uint wid = tgid_x; wid < total_work; wid += p.grid_x) {
        const uint task_idx = (n_blocks == 32u) ? (wid >> 5) : (wid / n_blocks);
        const uint raw_n_blk = (n_blocks == 32u) ? (wid & 31u) : (wid - task_idx * n_blocks);
        // Expert-staggered n_blk permutation (`clade:RFC-131` M2) breaks FP32 atomicAdd L2
        // cacheline contention when multiple experts accumulate into the same token row.
        const uint n_blk = (n_blocks == 32u)
            ? ((raw_n_blk + task_idx * 5u) & 31u)
            : ((raw_n_blk + task_idx * 5u) % n_blocks);
        const uint2 tk = tasks[task_idx];
        const uint expert = tk.x;
        const uint m_start = tk.y >> 16;
        const uint m_cnt = tk.y & 0xFFFFu;

        if (tid < m_cnt) {
            const uint slot = sorted_slots[m_start + tid];
            s_slots[tid] = slot;
            s_toks[tid] = slot / p.top_k;
            s_w[tid] = top_weights[slot];
        }
        threadgroup_barrier_all();

        const uint n_tile_warp = n_blk * 4u + sg_id;
        const bool warp_valid = n_tile_warp < n_tiles_expert;
        const size_t warp_tile_base =
            (static_cast<size_t>(expert) * static_cast<size_t>(n_tiles_expert) +
             static_cast<size_t>(warp_valid ? n_tile_warp : 0u)) *
            static_cast<size_t>(k_tiles);

        const bfloat* a_ptr =
            (a_r < m_cnt) ? (inter + static_cast<size_t>(s_slots[a_r]) * static_cast<size_t>(K)) : nullptr;

        float c[1][2][4] = {{{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}}};

        auto issue_stage = [&](uint stage, uint kt) {
            const uint gk_a = kt * BK + (a_c8 << 3);
            if (a_r < 8u || m_cnt > 8u) {
                if (inter_aligned16) {
                    const bool pred = (a_ptr != nullptr);
                    q4_cp_async_16(&sA[stage][a_ks][swizzle_c4(a_r, a_c4)], pred ? (a_ptr + gk_a) : inter, pred);
                } else {
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (a_ptr != nullptr) {
                        const uint* up = reinterpret_cast<const uint*>(a_ptr + gk_a);
                        v = make_uint4(up[0], up[1], up[2], up[3]);
                    }
                    sA[stage][a_ks][swizzle_c4(a_r, a_c4)] = v;
                }
            }
            const size_t tile_idx = warp_tile_base + static_cast<size_t>(kt);
            cp_async_compressed_w_sb<4>(
                sW[stage][sg_id], sSB[stage][sg_id], down_marlin + tile_idx * 32u, sb_marlin + tile_idx * 16u, lane,
                warp_valid);
            q4_cp_async_commit();
        };

        const uint pre = min(k_tiles, STAGES - 1u);
#pragma unroll
        for (uint i = 0u; i < STAGES - 1u; ++i) {
            if (i < pre) issue_stage(i, i);
        }
        for (uint kt = 0u; kt < k_tiles; ++kt) {
            const uint cur = kt % STAGES;
            if (kt + 1u < k_tiles) q4_cp_async_wait1();
            else q4_cp_async_wait0();
            threadgroup_barrier_all();
            if (kt + (STAGES - 1u) < k_tiles) issue_stage((kt + (STAGES - 1u)) % STAGES, kt + (STAGES - 1u));
            if (warp_valid) {
                marlin_smem_mma_k64<4, 1u>(sA[cur], sW[cur][sg_id], sSB[cur][sg_id], lane, a_row_off, a_c4_off, c);
            }
        }

        const uint r0 = gid;
        const uint r1 = gid + 8u;
        const uint warp_n = n_blk * BN + sg_id * 16u;
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            const uint gn = warp_n + ni * 8u + tid4 * 2u;
            if (gn < p.D) {
                if (r0 < m_cnt) {
                    const float wt0 = s_w[r0];
                    float* dst = accum_f32 + static_cast<size_t>(s_toks[r0]) * static_cast<size_t>(p.D) + gn;
                    atomicAdd(dst, c[0][ni][0] * wt0);
                    if (gn + 1u < p.D) atomicAdd(dst + 1u, c[0][ni][1] * wt0);
                }
                if (r1 < m_cnt) {
                    const float wt1 = s_w[r1];
                    float* dst = accum_f32 + static_cast<size_t>(s_toks[r1]) * static_cast<size_t>(p.D) + gn;
                    atomicAdd(dst, c[0][ni][2] * wt1);
                    if (gn + 1u < p.D) atomicAdd(dst + 1u, c[0][ni][3] * wt1);
                }
            }
        }
        threadgroup_barrier_all();
    }
}

// Zero-SMEM, Zero-Barrier, Warp-per-Tile streaming `ld.global.cs` 4-bit dot for `M in {1,2,3,4}`:
// Dequantizes each weight tile ONCE in registers and multiplies across all `M` token rows while
// keeping `x` / `inter` / `accum_f32` pinned in A100's 40 MB L2 cache!
template <uint M>
__device__ __forceinline__ void marlin_dot_k64_nrow_4b_cs(
    const bfloat* const (&xs)[M],
    uint k_base,
    const uint4* w_tile,
    const uint* sb_tile,
    uint lane,
    float (&a0)[M],
    float (&a1)[M]
) {
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint sb0 = __ldg(sb_tile + gid);
    const uint sb1 = __ldg(sb_tile + 8u + gid);
    const float sc0 = __uint_as_float(sb0 << 16);
    const float bi0 = __uint_as_float(sb0 & 0xffff0000u);
    const float sc1 = __uint_as_float(sb1 << 16);
    const float bi1 = __uint_as_float(sb1 & 0xffff0000u);

    const uint4 q = q4_ldcs_u4(w_tile + lane);
    const uint qw[4] = {q.x, q.y, q.z, q.w};
    float sx[M], d0[M], d1[M];
#pragma unroll
    for (uint m = 0u; m < M; ++m) {
        sx[m] = 0.0f;
        d0[m] = 0.0f;
        d1[m] = 0.0f;
    }
#pragma unroll
    for (uint ks = 0u; ks < 4u; ++ks) {
        const uint k_off = k_base + ks * 16u + tid4 * 2u;
        const uint w = qw[ks];
        const float f00 = __uint_as_float(0x41800000u | ((w & 0x0000000Fu) << 19));
        const float f01 = __uint_as_float(0x41800000u | ((w & 0x000F0000u) << 3));
        const float f02 = __uint_as_float(0x41800000u | ((w & 0x000000F0u) << 15));
        const float f03 = __uint_as_float(0x41800000u | ((w & 0x00F00000u) >> 1));
        const float f10 = __uint_as_float(0x41800000u | ((w & 0x00000F00u) << 11));
        const float f11 = __uint_as_float(0x41800000u | ((w & 0x0F000000u) >> 5));
        const float f12 = __uint_as_float(0x41800000u | ((w & 0x0000F000u) << 7));
        const float f13 = __uint_as_float(0x41800000u | ((w & 0xF0000000u) >> 9));
#pragma unroll
        for (uint m = 0u; m < M; ++m) {
            const uint p0 = __ldg(reinterpret_cast<const uint*>(xs[m] + k_off));
            const uint p1 = __ldg(reinterpret_cast<const uint*>(xs[m] + k_off + 8u));
            const float x0 = __uint_as_float(p0 << 16);
            const float x1 = __uint_as_float(p0 & 0xffff0000u);
            const float x2 = __uint_as_float(p1 << 16);
            const float x3 = __uint_as_float(p1 & 0xffff0000u);
            sx[m] += (x0 + x1) + (x2 + x3);
            d0[m] = fmaf(f00, x0, fmaf(f01, x1, fmaf(f02, x2, fmaf(f03, x3, d0[m]))));
            d1[m] = fmaf(f10, x0, fmaf(f11, x1, fmaf(f12, x2, fmaf(f13, x3, d1[m]))));
        }
    }
    const float b0a = fmaf(-16.0f, sc0, bi0);
    const float b1a = fmaf(-16.0f, sc1, bi1);
#pragma unroll
    for (uint m = 0u; m < M; ++m) {
        a0[m] = fmaf(sc0, d0[m], fmaf(b0a, sx[m], a0[m]));
        a1[m] = fmaf(sc1, d1[m], fmaf(b1a, sx[m], a1[m]));
    }
}

template <uint M>
__device__ __forceinline__ void moe_gate_up_small_warp_m(
    const bfloat* __restrict__ x,
    const uint* __restrict__ sorted_slots,
    uint m_start,
    size_t tile_base,
    uint k_tiles,
    const uint4* __restrict__ gu_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ inter_out,
    uint pair_tile,
    uint lane,
    const MarlinMoeParams& p
) {
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint K = p.D;
    uint slots[M];
    const bfloat* xs[M];
    float gv[M], uv[M];
#pragma unroll
    for (uint m = 0u; m < M; ++m) {
        slots[m] = sorted_slots[m_start + m];
        xs[m] = x + static_cast<size_t>(slots[m] / p.top_k) * static_cast<size_t>(K);
        gv[m] = 0.0f;
        uv[m] = 0.0f;
    }
    for (uint kt = 0u; kt < k_tiles; ++kt) {
        const size_t ti = tile_base + static_cast<size_t>(kt);
        marlin_dot_k64_nrow_4b_cs<M>(xs, kt * 64u, gu_marlin + ti * 32u, sb_marlin + ti * 16u, lane, gv, uv);
    }
    const uint gn = pair_tile * 8u + gid;
#pragma unroll
    for (uint m = 0u; m < M; ++m) {
        const float g = reduce_tid4(gv[m]);
        const float u = reduce_tid4(uv[m]);
        if (tid4 == 0u && gn < p.I) {
            inter_out[static_cast<size_t>(slots[m]) * static_cast<size_t>(p.I) + gn] = bfloat(q4_silu(g) * u);
        }
    }
}

// Zero-SMEM, Zero-Barrier Warp-per-Tile persistent GEMV for `m_cnt in {1..4}` MoE Gate+Up+SwiGLU:
// 0 B SMEM, 0 `__syncthreads()`, 48 warps/SM, `ld.global.cs` streaming weights -> HBM2e roofline!
__device__ __forceinline__ void moe_marlin_gate_up_small_4b_impl(
    const bfloat* __restrict__ x,
    const uint* __restrict__ sorted_slots,
    const uint2* __restrict__ tasks,
    const uint* __restrict__ tasks_meta,
    const uint4* __restrict__ gu_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ inter_out,
    const MarlinMoeParams& p,
    uint tgid_x
) {
    const uint num_small = tasks_meta[1];
    const uint pair_per_expert = (p.I + 7u) >> 3;
    const uint total_work = num_small * pair_per_expert;
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint warp_id0 = tgid_x * 4u + sg_id;
    if (warp_id0 >= total_work) {
        return;
    }

    const uint lane = thread_index_in_simdgroup();
    const uint k_tiles = p.D >> 6;
    const uint warp_stride = p.grid_x * 4u;

    for (uint wid = warp_id0; wid < total_work; wid += warp_stride) {
        const uint task_idx = (pair_per_expert == 64u) ? (wid >> 6) : (wid / pair_per_expert);
        const uint pair_tile = (pair_per_expert == 64u) ? (wid & 63u) : (wid - task_idx * pair_per_expert);
        const uint2 tk = tasks[MARLIN_SMALL_TASK_OFF + task_idx];
        const uint expert = tk.x;
        const uint m_start = tk.y >> 16;
        const uint m_cnt = tk.y & 0xFFFFu;
        const size_t tile_base =
            (static_cast<size_t>(expert) * static_cast<size_t>(pair_per_expert) + static_cast<size_t>(pair_tile)) *
            static_cast<size_t>(k_tiles);

        if (m_cnt == 1u) {
            moe_gate_up_small_warp_m<1u>(x, sorted_slots, m_start, tile_base, k_tiles, gu_marlin, sb_marlin, inter_out,
                                         pair_tile, lane, p);
        } else {
            moe_gate_up_small_warp_m<2u>(x, sorted_slots, m_start, tile_base, k_tiles, gu_marlin, sb_marlin, inter_out,
                                         pair_tile, lane, p);
        }
    }
}

template <uint M>
__device__ __forceinline__ void moe_down_small_warp_m(
    const bfloat* __restrict__ inter,
    const uint* __restrict__ sorted_slots,
    const float* __restrict__ top_weights,
    uint m_start,
    size_t tile_base,
    uint k_tiles,
    const uint4* __restrict__ down_marlin,
    const uint* __restrict__ sb_marlin,
    float* __restrict__ accum_f32,
    uint n_tile,
    uint lane,
    const MarlinMoeParams& p
) {
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint K = p.I;
    uint toks[M];
    float wts[M];
    const bfloat* xs[M];
    float a0[M], a1[M];
#pragma unroll
    for (uint m = 0u; m < M; ++m) {
        const uint slot = sorted_slots[m_start + m];
        toks[m] = slot / p.top_k;
        wts[m] = top_weights[slot];
        xs[m] = inter + static_cast<size_t>(slot) * static_cast<size_t>(K);
        a0[m] = 0.0f;
        a1[m] = 0.0f;
    }
    for (uint kt = 0u; kt < k_tiles; ++kt) {
        const size_t ti = tile_base + static_cast<size_t>(kt);
        marlin_dot_k64_nrow_4b_cs<M>(xs, kt * 64u, down_marlin + ti * 32u, sb_marlin + ti * 16u, lane, a0, a1);
    }
    const uint gn0 = n_tile * 16u + gid;
    const uint gn1 = gn0 + 8u;
#pragma unroll
    for (uint m = 0u; m < M; ++m) {
        const float v0 = reduce_tid4(a0[m]) * wts[m];
        const float v1 = reduce_tid4(a1[m]) * wts[m];
        if (tid4 == 0u) {
            float* row_dst = accum_f32 + static_cast<size_t>(toks[m]) * static_cast<size_t>(p.D);
            if (gn0 < p.D) atomicAdd(row_dst + gn0, v0);
            if (gn1 < p.D) atomicAdd(row_dst + gn1, v1);
        }
    }
}

// Zero-SMEM, Zero-Barrier Warp-per-Tile persistent GEMV for `m_cnt in {1..4}` MoE Down + atomicAdd:
// 0 B SMEM, 0 `__syncthreads()`, 48 warps/SM, `ld.global.cs` streaming weights -> HBM2e roofline!
__device__ __forceinline__ void moe_marlin_down_small_f32_4b_impl(
    const bfloat* __restrict__ inter,
    const uint* __restrict__ sorted_slots,
    const float* __restrict__ top_weights,
    const uint2* __restrict__ tasks,
    const uint* __restrict__ tasks_meta,
    const uint4* __restrict__ down_marlin,
    const uint* __restrict__ sb_marlin,
    float* __restrict__ accum_f32,
    const MarlinMoeParams& p,
    uint tgid_x
) {
    const uint num_small = tasks_meta[1];
    const uint n_tiles_expert = (p.D + 15u) >> 4;
    const uint total_work = num_small * n_tiles_expert;
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint warp_id0 = tgid_x * 4u + sg_id;
    if (warp_id0 >= total_work) {
        return;
    }

    const uint lane = thread_index_in_simdgroup();
    const uint k_tiles = p.I >> 6;
    const uint warp_stride = p.grid_x * 4u;

    for (uint wid = warp_id0; wid < total_work; wid += warp_stride) {
        const uint task_idx = (n_tiles_expert == 128u) ? (wid >> 7) : (wid / n_tiles_expert);
        const uint raw_n_tile = (n_tiles_expert == 128u) ? (wid & 127u) : (wid - task_idx * n_tiles_expert);
        // Expert-staggered n_tile permutation (`clade:RFC-131` M2) spreads concurrent FP32
        // atomicAdd traffic across disjoint L2 cachelines when 8 experts share a token.
        const uint n_tile = (n_tiles_expert == 128u)
            ? ((raw_n_tile + task_idx * 17u) & 127u)
            : ((raw_n_tile + task_idx * 17u) % n_tiles_expert);
        const uint2 tk = tasks[MARLIN_SMALL_TASK_OFF + task_idx];
        const uint expert = tk.x;
        const uint m_start = tk.y >> 16;
        const uint m_cnt = tk.y & 0xFFFFu;
        const size_t tile_base =
            (static_cast<size_t>(expert) * static_cast<size_t>(n_tiles_expert) + static_cast<size_t>(n_tile)) *
            static_cast<size_t>(k_tiles);

        if (m_cnt == 1u) {
            moe_down_small_warp_m<1u>(inter, sorted_slots, top_weights, m_start, tile_base, k_tiles, down_marlin,
                                      sb_marlin, accum_f32, n_tile, lane, p);
        } else {
            moe_down_small_warp_m<2u>(inter, sorted_slots, top_weights, m_start, tile_base, k_tiles, down_marlin,
                                      sb_marlin, accum_f32, n_tile, lane, p);
        }
    }
}

// -----------------------------------------------------------------------------------------------
// 7. Narrow-N (BN=32, 2-warp) 3-Stage cp.async Marlin GEMM (e.g. hc.down N=260, K=8192)
// -----------------------------------------------------------------------------------------------

template <int BITS, uint BM>
__device__ __forceinline__ void qmm_marlin_bn32_impl(
    const bfloat* __restrict__ x,
    const uint4* __restrict__ w_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ y,
    float* __restrict__ partial,
    uint* __restrict__ done,
    const MarlinGemmParams& p,
    uint3 tgid
) {
    constexpr uint STAGES = 3u;
    constexpr uint BN = 32u;
    constexpr uint BK = 64u;
    constexpr uint M_TILES = BM / 16u;
    constexpr uint W_STRIDE_U4 = (BITS == 4) ? 32u : 64u;

    __shared__ uint4 sA[STAGES][2][BM * 4u];
    __shared__ uint4 sW[STAGES][2u][W_STRIDE_U4];
    __shared__ __align__(16) uint sSB[STAGES][2u][16u];
    __shared__ uint s_is_last;

    const uint m_block = tgid.y * BM;
    const uint n_block = tgid.x * BN;
    if (m_block >= p.M || n_block >= p.N) {
        return;
    }

    const uint K = p.K;
    const uint k_tiles = K >> 6;
    const uint split_k = p.split_k;
    const uint kt_per_split = (k_tiles + split_k - 1u) / split_k;
    const uint kt_start = tgid.z * kt_per_split;
    const uint kt_end = min(kt_start + kt_per_split, k_tiles);
    const uint kt_len = (kt_end > kt_start) ? (kt_end - kt_start) : 0u;

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();  // 0..1
    const uint tid = sg_id * 32u + lane;                  // 0..63

    const uint a_r0 = tid >> 3;  // 0..7 (each thread loads 2 rows per M_TILE: a_r0 and a_r0+8)
    const uint a_c8 = tid & 7u;
    const uint a_ks = a_c8 >> 2;
    const uint a_c4 = a_c8 & 3u;

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off = mat >> 1;

    const uint n_tile_warp = tgid.x * 2u + sg_id;
    const uint n_tiles_total = (p.N + 15u) >> 4;
    const bool warp_valid = n_tile_warp < n_tiles_total;
    const size_t warp_tile_base =
        static_cast<size_t>(warp_valid ? n_tile_warp : 0u) * static_cast<size_t>(k_tiles);

    const bool x_aligned16 = ((reinterpret_cast<size_t>(x) & 15u) == 0u);
    const bool y_aligned4 = ((p.N & 1u) == 0u) && ((reinterpret_cast<size_t>(y) & 3u) == 0u);

    float c[M_TILES][2][4];
#pragma unroll
    for (uint mi = 0u; mi < M_TILES; ++mi) {
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            c[mi][ni][0] = 0.0f;
            c[mi][ni][1] = 0.0f;
            c[mi][ni][2] = 0.0f;
            c[mi][ni][3] = 0.0f;
        }
    }

    auto issue_stage = [&](uint stage, uint kt) {
        const uint gk_a = kt * BK + (a_c8 << 3);
        if (x_aligned16) {
#pragma unroll
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                const uint ar0 = mi * 16u + a_r0;
                const uint ar1 = ar0 + 8u;
                const uint gm0 = m_block + ar0;
                const uint gm1 = m_block + ar1;
                const bool p0 = (gm0 < p.M);
                const bool p1 = (gm1 < p.M);
                q4_cp_async_16(&sA[stage][a_ks][swizzle_c4(ar0, a_c4)],
                               p0 ? (x + static_cast<size_t>(gm0) * static_cast<size_t>(K) + gk_a) : x, p0);
                q4_cp_async_16(&sA[stage][a_ks][swizzle_c4(ar1, a_c4)],
                               p1 ? (x + static_cast<size_t>(gm1) * static_cast<size_t>(K) + gk_a) : x, p1);
            }
        } else {
#pragma unroll
            for (uint mi = 0u; mi < M_TILES; ++mi) {
                const uint ar0 = mi * 16u + a_r0;
                const uint ar1 = ar0 + 8u;
                const uint gm0 = m_block + ar0;
                const uint gm1 = m_block + ar1;
                uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
                if (gm0 < p.M) {
                    const uint* up = reinterpret_cast<const uint*>(x + static_cast<size_t>(gm0) * static_cast<size_t>(K) + gk_a);
                    v0 = make_uint4(up[0], up[1], up[2], up[3]);
                }
                if (gm1 < p.M) {
                    const uint* up = reinterpret_cast<const uint*>(x + static_cast<size_t>(gm1) * static_cast<size_t>(K) + gk_a);
                    v1 = make_uint4(up[0], up[1], up[2], up[3]);
                }
                sA[stage][a_ks][swizzle_c4(ar0, a_c4)] = v0;
                sA[stage][a_ks][swizzle_c4(ar1, a_c4)] = v1;
            }
        }
        const size_t tile_idx = warp_tile_base + static_cast<size_t>(kt);
        cp_async_compressed_w_sb<BITS>(
            sW[stage][sg_id], sSB[stage][sg_id],
            w_marlin + tile_idx * W_STRIDE_U4, sb_marlin + tile_idx * 16u, lane, warp_valid);
        q4_cp_async_commit();
    };

    if (kt_len > 0u) {
        const uint pre = min(kt_len, STAGES - 1u);
#pragma unroll
        for (uint i = 0u; i < STAGES - 1u; ++i) {
            if (i < pre) issue_stage(i, kt_start + i);
        }
        for (uint step = 0u; step < kt_len; ++step) {
            const uint cur = step % STAGES;
            if (step + 1u < kt_len) q4_cp_async_wait1();
            else q4_cp_async_wait0();
            threadgroup_barrier_all();
            if (step + (STAGES - 1u) < kt_len) {
                issue_stage((step + (STAGES - 1u)) % STAGES, kt_start + step + (STAGES - 1u));
            }
            if (warp_valid) {
                marlin_smem_mma_k64<BITS, M_TILES>(
                    sA[cur], sW[cur][sg_id], sSB[cur][sg_id], lane, a_row_off, a_c4_off, c);
            }
        }
    }

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint warp_n = sg_id * 16u;

    auto store_pair = [&](uint r_local, uint col_local, float v0, float v1) {
        const uint gm = m_block + r_local;
        const uint gn = n_block + col_local;
        if (gm >= p.M || gn >= p.N) return;
        bfloat* dst = y + static_cast<size_t>(gm) * static_cast<size_t>(p.N) + gn;
        if (gn + 1u < p.N) {
            const uint packed = q4_f32x2_to_bf16x2(v0, v1);
            if (y_aligned4) *reinterpret_cast<uint*>(dst) = packed;
            else { dst[0].bits = static_cast<ushort>(packed & 0xffffu); dst[1].bits = static_cast<ushort>(packed >> 16); }
        } else {
            dst[0] = bfloat(v0);
        }
    };

    if (split_k == 1u) {
#pragma unroll
        for (uint mi = 0u; mi < M_TILES; ++mi) {
            const uint r0 = mi * 16u + gid;
            const uint r1 = r0 + 8u;
#pragma unroll
            for (uint ni = 0u; ni < 2u; ++ni) {
                const uint col_local = warp_n + ni * 8u + tid4 * 2u;
                store_pair(r0, col_local, c[mi][ni][0], c[mi][ni][1]);
                store_pair(r1, col_local, c[mi][ni][2], c[mi][ni][3]);
            }
        }
        return;
    }

    constexpr uint ELEMS = BM * BN;
    const uint grid_x = (p.N + BN - 1u) / BN;
    const uint tile_id = tgid.y * grid_x + tgid.x;
    const size_t split_base = (static_cast<size_t>(tile_id) * static_cast<size_t>(split_k) + static_cast<size_t>(tgid.z)) *
                              static_cast<size_t>(ELEMS);
#pragma unroll
    for (uint mi = 0u; mi < M_TILES; ++mi) {
        const uint r0 = mi * 16u + gid;
        const uint r1 = r0 + 8u;
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            const uint col_local = warp_n + ni * 8u + tid4 * 2u;
            *reinterpret_cast<float2*>(partial + split_base + r0 * BN + col_local) =
                make_float2(c[mi][ni][0], c[mi][ni][1]);
            *reinterpret_cast<float2*>(partial + split_base + r1 * BN + col_local) =
                make_float2(c[mi][ni][2], c[mi][ni][3]);
        }
    }
    threadgroup_barrier_all();
    __threadfence();

    if (tid == 0u) {
        const uint prev = atomicAdd(done + tile_id, 1u);
        const uint last = (prev == split_k - 1u) ? 1u : 0u;
        s_is_last = last;
        if (last != 0u) done[tile_id] = 0u;
    }
    threadgroup_barrier_all();

    if (s_is_last != 0u) {
        const size_t tile_base = static_cast<size_t>(tile_id) * static_cast<size_t>(split_k) * static_cast<size_t>(ELEMS);
#pragma unroll
        for (uint mi = 0u; mi < M_TILES; ++mi) {
            const uint r0 = mi * 16u + gid;
            const uint r1 = r0 + 8u;
#pragma unroll
            for (uint ni = 0u; ni < 2u; ++ni) {
                const uint col_local = warp_n + ni * 8u + tid4 * 2u;
                float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
                for (uint sp = 0u; sp < split_k; ++sp) {
                    const size_t base = tile_base + static_cast<size_t>(sp) * static_cast<size_t>(ELEMS);
                    const float2 v0 = marlin_ldcg_f32x2(partial + base + r0 * BN + col_local);
                    const float2 v1 = marlin_ldcg_f32x2(partial + base + r1 * BN + col_local);
                    s00 += v0.x; s01 += v0.y; s10 += v1.x; s11 += v1.y;
                }
                store_pair(r0, col_local, s00, s01);
                store_pair(r1, col_local, s10, s11);
            }
        }
    }
}

// -----------------------------------------------------------------------------------------------
// 8. Small-M (M = 1..4) Direct Marlin-Layout GEMV Kernels (ZERO MMA waste, same MarlinWeight!)
// -----------------------------------------------------------------------------------------------

template <int BITS, bool IS_SWIGLU>
__device__ __forceinline__ void qmv_marlin_impl(
    const bfloat* __restrict__ x,
    const uint4* __restrict__ w_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ y,
    float* __restrict__ partial,
    uint* __restrict__ done,
    const MarlinGemmParams& p,
    uint3 tgid
) {
    constexpr uint BK = 64u;
    constexpr uint W_STRIDE_U4 = (BITS == 4) ? 32u : 64u;
    constexpr uint TILE_OUT = IS_SWIGLU ? 8u : 16u;

    // Zero sW/sSB SMEM! Direct register `__ldg` of coalesced 512B Marlin tiles -> 16 CTAs/SM!
    __shared__ float s_red[4u][2u][16u];  // [warp][m=0..1][row_in_tile] = 512 B!
    __shared__ uint s_is_last;

    const uint n_tile = tgid.x;
    const uint n_tiles_total = IS_SWIGLU ? ((p.N + 7u) >> 3) : ((p.N + 15u) >> 4);
    if (n_tile >= n_tiles_total || p.M == 0u) {
        return;
    }

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint tid = sg_id * 32u + lane;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint M = min(p.M, 2u);
    const uint K = p.K;
    const uint k_tiles = K >> 6;
    const uint split_k = p.split_k;
    const uint kt_per_split = (k_tiles + split_k - 1u) / split_k;
    const uint split_kt0 = tgid.z * kt_per_split;
    const uint split_kt1 = min(split_kt0 + kt_per_split, k_tiles);
    const size_t tile_base_n = static_cast<size_t>(n_tile) * static_cast<size_t>(k_tiles);

    const bfloat* xr0 = x;
    const bfloat* xr1 = (M == 2u) ? (x + static_cast<size_t>(K)) : x;

    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    if (M == 1u) {
        for (uint kt = split_kt0 + sg_id; kt < split_kt1; kt += 4u) {
            const size_t tile_idx = tile_base_n + static_cast<size_t>(kt);
            marlin_dot_k64_1row<BITS>(
                xr0, kt * BK, w_marlin + tile_idx * W_STRIDE_U4, sb_marlin + tile_idx * 16u, lane, a00, a01);
        }
    } else {
        for (uint kt = split_kt0 + sg_id; kt < split_kt1; kt += 4u) {
            const size_t tile_idx = tile_base_n + static_cast<size_t>(kt);
            marlin_dot_k64_2row<BITS>(
                xr0, xr1, kt * BK, w_marlin + tile_idx * W_STRIDE_U4, sb_marlin + tile_idx * 16u, lane,
                a00, a01, a10, a11);
        }
    }

    a00 = reduce_tid4(a00);
    a01 = reduce_tid4(a01);
    if (tid4 == 0u) {
        s_red[sg_id][0][gid] = a00;
        s_red[sg_id][0][8u + gid] = a01;
    }
    if (M == 2u) {
        a10 = reduce_tid4(a10);
        a11 = reduce_tid4(a11);
        if (tid4 == 0u) {
            s_red[sg_id][1][gid] = a10;
            s_red[sg_id][1][8u + gid] = a11;
        }
    }
    threadgroup_barrier_all();

    if (split_k == 1u) {
        if (sg_id == 0u && lane < 16u) {
            if constexpr (IS_SWIGLU) {
                if (lane < 8u) {
                    const uint gn = n_tile * 8u + lane;
                    if (gn < p.N) {
                        for (uint m = 0u; m < M; ++m) {
                            const float g = (s_red[0][m][lane] + s_red[1][m][lane]) + (s_red[2][m][lane] + s_red[3][m][lane]);
                            const float u = (s_red[0][m][8u + lane] + s_red[1][m][8u + lane]) +
                                            (s_red[2][m][8u + lane] + s_red[3][m][8u + lane]);
                            y[static_cast<size_t>(m) * static_cast<size_t>(p.N) + gn] = bfloat(q4_silu(g) * u);
                        }
                    }
                }
            } else {
                const uint gn = n_tile * 16u + lane;
                if (gn < p.N) {
                    for (uint m = 0u; m < M; ++m) {
                        const float sum = (s_red[0][m][lane] + s_red[1][m][lane]) + (s_red[2][m][lane] + s_red[3][m][lane]);
                        y[static_cast<size_t>(m) * static_cast<size_t>(p.N) + gn] = bfloat(sum);
                    }
                }
            }
        }
        return;
    }

    constexpr uint ELEMS = 2u * 16u;
    const size_t split_base = (static_cast<size_t>(n_tile) * static_cast<size_t>(split_k) + static_cast<size_t>(tgid.z)) *
                              static_cast<size_t>(ELEMS);
    if (tid < M * 16u) {
        const uint m = tid >> 4;
        const uint r = tid & 15u;
        partial[split_base + m * 16u + r] =
            (s_red[0][m][r] + s_red[1][m][r]) + (s_red[2][m][r] + s_red[3][m][r]);
    }
    threadgroup_barrier_all();
    __threadfence();

    if (tid == 0u) {
        const uint prev = atomicAdd(done + n_tile, 1u);
        const uint last = (prev == split_k - 1u) ? 1u : 0u;
        s_is_last = last;
        if (last != 0u) done[n_tile] = 0u;
    }
    threadgroup_barrier_all();

    if (s_is_last != 0u && sg_id == 0u && lane < TILE_OUT) {
        const size_t tile_base = static_cast<size_t>(n_tile) * static_cast<size_t>(split_k) * static_cast<size_t>(ELEMS);
        const uint gn = n_tile * TILE_OUT + lane;
        if (gn < p.N) {
            for (uint m = 0u; m < M; ++m) {
                if constexpr (IS_SWIGLU) {
                    float g = 0.0f, u = 0.0f;
                    for (uint sp = 0u; sp < split_k; ++sp) {
                        const size_t base = tile_base + static_cast<size_t>(sp) * static_cast<size_t>(ELEMS) + m * 16u;
                        g += q4q::q4_ldcg_f32(partial + base + lane);
                        u += q4q::q4_ldcg_f32(partial + base + 8u + lane);
                    }
                    y[static_cast<size_t>(m) * static_cast<size_t>(p.N) + gn] = bfloat(q4_silu(g) * u);
                } else {
                    float sum = 0.0f;
                    for (uint sp = 0u; sp < split_k; ++sp) {
                        const size_t base = tile_base + static_cast<size_t>(sp) * static_cast<size_t>(ELEMS) + m * 16u;
                        sum += q4q::q4_ldcg_f32(partial + base + lane);
                    }
                    y[static_cast<size_t>(m) * static_cast<size_t>(p.N) + gn] = bfloat(sum);
                }
            }
        }
    }
}

// Small-M (S = 1..2) fused HC scale_silu + Marlin up + post_mix + inject GEMV (zero sW SMEM!).
template <int BITS>
__device__ __forceinline__ void hc_up_post_mix_marlin_gemv_impl(
    const bfloat* __restrict__ down,
    const bfloat* __restrict__ normed,
    const uint4* __restrict__ up_marlin,
    const uint* __restrict__ up_sb,
    bfloat* __restrict__ mixed_out,
    bfloat* __restrict__ inject_out,
    const MarlinHcUpParams& p,
    uint3 tgid
) {
    constexpr uint BK = 64u;
    constexpr uint W_STRIDE_U4 = (BITS == 4) ? 32u : 64u;
    __shared__ bfloat s_silu[2u][256u];  // 1 KiB
    __shared__ float s_mix[4u][2u][16u];  // 512 B

    const uint d_block = tgid.x * 16u;
    const uint S = min(p.S, 2u);
    if (d_block >= p.D || S == 0u) return;

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint tid = sg_id * 32u + lane;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const float inv_hc = 1.0f / static_cast<float>(p.HC);
    const uint K = p.lowrank;
    const uint k_tiles = K >> 6;
    const uint n_tile_warp = (sg_id * p.D + d_block) >> 4;
    const size_t warp_tile_base = static_cast<size_t>(n_tile_warp) * static_cast<size_t>(k_tiles);

    if (tgid.x == 0u && p.emit_inject != 0u && tid < S * p.HC) {
        const uint m = tid / p.HC;
        const uint cc = tid - m * p.HC;
        const float dv = static_cast<float>(down[static_cast<size_t>(m) * static_cast<size_t>(p.down_dim) + K + cc]) * inv_hc;
        inject_out[static_cast<size_t>(m) * static_cast<size_t>(p.HC) + cc] = bfloat(2.0f * q4_sigmoid(dv));
    }

    for (uint idx = tid; idx < S * K; idx += 128u) {
        const uint m = idx / K;
        const uint k = idx - m * K;
        const float v = static_cast<float>(down[static_cast<size_t>(m) * static_cast<size_t>(p.down_dim) + k]) * inv_hc;
        s_silu[m][k] = bfloat(q4_silu(v));
    }
    threadgroup_barrier_all();

    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    if (S == 1u) {
        for (uint kt = 0u; kt < k_tiles; ++kt) {
            const size_t tile_idx = warp_tile_base + static_cast<size_t>(kt);
            marlin_dot_k64_1row<BITS, false>(
                s_silu[0], kt * BK, up_marlin + tile_idx * W_STRIDE_U4, up_sb + tile_idx * 16u, lane, a00, a01);
        }
    } else {
        for (uint kt = 0u; kt < k_tiles; ++kt) {
            const size_t tile_idx = warp_tile_base + static_cast<size_t>(kt);
            marlin_dot_k64_2row<BITS, false>(
                s_silu[0], s_silu[1], kt * BK, up_marlin + tile_idx * W_STRIDE_U4, up_sb + tile_idx * 16u, lane,
                a00, a01, a10, a11);
        }
    }

    const size_t hc_d = static_cast<size_t>(p.HC) * static_cast<size_t>(p.D);
    a00 = reduce_tid4(a00);
    a01 = reduce_tid4(a01);
    if (tid4 == 0u) {
        const float n0 = static_cast<float>(normed[static_cast<size_t>(sg_id) * p.D + d_block + gid]);
        const float n1 = static_cast<float>(normed[static_cast<size_t>(sg_id) * p.D + d_block + gid + 8u]);
        s_mix[sg_id][0][gid] = q4_sigmoid(a00) * n0;
        s_mix[sg_id][0][8u + gid] = q4_sigmoid(a01) * n1;
    }
    if (S == 2u) {
        a10 = reduce_tid4(a10);
        a11 = reduce_tid4(a11);
        if (tid4 == 0u) {
            const float n0 = static_cast<float>(normed[hc_d + static_cast<size_t>(sg_id) * p.D + d_block + gid]);
            const float n1 = static_cast<float>(normed[hc_d + static_cast<size_t>(sg_id) * p.D + d_block + gid + 8u]);
            s_mix[sg_id][1][gid] = q4_sigmoid(a10) * n0;
            s_mix[sg_id][1][8u + gid] = q4_sigmoid(a11) * n1;
        }
    }
    threadgroup_barrier_all();

    if (tid < S * 16u) {
        const uint m = tid >> 4;
        const uint c = tid & 15u;
        const uint gd = d_block + c;
        if (gd < p.D) {
            const float sum = (s_mix[0][m][c] + s_mix[1][m][c]) + (s_mix[2][m][c] + s_mix[3][m][c]);
            mixed_out[static_cast<size_t>(m) * static_cast<size_t>(p.D) + gd] = bfloat(sum * inv_hc);
        }
    }
}

// Fused SM80+ HC [none | bf16 | f32 inject] + grouped RMSNorm -> normed_out + Marlin down_proj
// (`clade:RFC-129` M1 Fusion A). Grid: (ceil(N/16), S, 1), block: (32, 8, 1), 1.5 KiB SMEM.
// Eliminates 81 launches/barriers and 81x `normed_out` HBM re-reads for S <= 4.
template <int BITS>
__device__ __forceinline__ void hc_inject_norm_down_marlin_impl(
    const bfloat* __restrict__ h_in,
    bfloat* __restrict__ h_out,
    const void* __restrict__ prev_x_raw,
    const bfloat* __restrict__ inject,
    const bfloat* __restrict__ w_norm,
    bfloat* __restrict__ normed_out,
    const uint4* __restrict__ down_marlin,
    const uint* __restrict__ down_sb,
    bfloat* __restrict__ down_out,
    const MarlinHcInjectNormDownParams& p,
    uint3 tgid
) {
    constexpr uint W_STRIDE_U4 = (BITS == 4) ? 32u : 64u;
    __shared__ float s_sq[8u];
    __shared__ __align__(16) bfloat s_normed[8u][64u];
    __shared__ float s_partial[8u][16u];

    const uint n_tile = tgid.x;
    const uint s = tgid.y;
    const uint row0 = n_tile * 16u;
    if (row0 >= p.N || s >= p.S) {
        return;
    }

    const uint lane = thread_index_in_simdgroup();
    const uint warp = simdgroup_index_in_threadgroup();  // 0..7
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint c = warp >> 1;          // 0..3 (HC == 4)
    const uint half_c = warp & 1u;     // 0..1
    const uint k_len = p.D >> 1;       // <= 1024, multiple of 64
    const uint k_tiles_warp = k_len >> 6;  // <= 16
    const uint k_tiles_total = (p.HC * p.D) >> 6;
    const uint kt_base = warp * k_tiles_warp;
    const bool write_global = (n_tile == 0u);

    const size_t h_base =
        (static_cast<size_t>(s) * static_cast<size_t>(p.HC) + static_cast<size_t>(c)) * static_cast<size_t>(p.D) +
        static_cast<size_t>(half_c) * static_cast<size_t>(k_len);
    const size_t x_base =
        static_cast<size_t>(s) * static_cast<size_t>(p.D) + static_cast<size_t>(half_c) * static_cast<size_t>(k_len);
    const size_t w_base =
        static_cast<size_t>(c) * static_cast<size_t>(p.D) + static_cast<size_t>(half_c) * static_cast<size_t>(k_len);
    const float inj =
        (p.inject_mode != 0u) ? static_cast<float>(inject[static_cast<size_t>(s) * static_cast<size_t>(p.HC) + c]) : 0.0f;

    const bfloat* h_row = h_in + h_base;
    bfloat* ho_row = h_out + h_base;
    const bfloat* x_bf16_row = reinterpret_cast<const bfloat*>(prev_x_raw) + x_base;
    const float* x_f32_row = reinterpret_cast<const float*>(prev_x_raw) + x_base;
    const bfloat* w_row = w_norm + w_base;
    bfloat* n_row = normed_out + h_base;

    // Pass 1: compute injected `u` into registers (16 uint pairs = 32 bf16 elements per lane).
    uint u_pairs[16u];
    float sq = 0.0f;
#pragma unroll
    for (uint kt = 0u; kt < 16u; ++kt) {
        if (kt < k_tiles_warp) {
            const uint k_rel = kt * 64u + lane * 2u;
            const uint hp = __ldg(reinterpret_cast<const uint*>(h_row + k_rel));
            uint up = hp;
            if (p.inject_mode == 1u) {
                const uint xp = __ldg(reinterpret_cast<const uint*>(x_bf16_row + k_rel));
                const float h0 = __uint_as_float(hp << 16);
                const float h1 = __uint_as_float(hp & 0xffff0000u);
                const float x0 = __uint_as_float(xp << 16);
                const float x1 = __uint_as_float(xp & 0xffff0000u);
                up = q4_f32x2_to_bf16x2(fmaf(inj, x0, h0), fmaf(inj, x1, h1));
                if (write_global) {
                    *reinterpret_cast<uint*>(ho_row + k_rel) = up;
                }
            } else if (p.inject_mode == 2u) {
                const float2 xf = __ldg(reinterpret_cast<const float2*>(x_f32_row + k_rel));
                const float h0 = __uint_as_float(hp << 16);
                const float h1 = __uint_as_float(hp & 0xffff0000u);
                const uint xr = q4_f32x2_to_bf16x2(xf.x, xf.y);
                const float x0 = __uint_as_float(xr << 16);
                const float x1 = __uint_as_float(xr & 0xffff0000u);
                up = q4_f32x2_to_bf16x2(fmaf(inj, x0, h0), fmaf(inj, x1, h1));
                if (write_global) {
                    *reinterpret_cast<uint*>(ho_row + k_rel) = up;
                }
            }
            const float u0 = __uint_as_float(up << 16);
            const float u1 = __uint_as_float(up & 0xffff0000u);
            sq = fmaf(u0, u0, fmaf(u1, u1, sq));
            u_pairs[kt] = up;
        }
    }

    const float w_sq = simd_sum(sq);
    if (lane == 0u) {
        s_sq[warp] = w_sq;
    }
    threadgroup_barrier_all();

    const float inv_rms = rsqrtf((s_sq[2u * c] + s_sq[2u * c + 1u]) / static_cast<float>(p.D) + p.eps);

    // Pass 2: normalize tile-by-tile directly into warp-private s_normed[warp][64] and run
    // marlin_dot_k64_1row with zero block barriers!
    const size_t n_tile_base = static_cast<size_t>(n_tile) * static_cast<size_t>(k_tiles_total);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
#pragma unroll
    for (uint kt = 0u; kt < 16u; ++kt) {
        if (kt < k_tiles_warp) {
            const uint k_rel = kt * 64u + lane * 2u;
            const uint up = u_pairs[kt];
            const uint wp = __ldg(reinterpret_cast<const uint*>(w_row + k_rel));
            const float u0 = __uint_as_float(up << 16);
            const float u1 = __uint_as_float(up & 0xffff0000u);
            const float w0 = __uint_as_float(wp << 16);
            const float w1 = __uint_as_float(wp & 0xffff0000u);
            const uint np = q4_f32x2_to_bf16x2(u0 * inv_rms * w0, u1 * inv_rms * w1);
            reinterpret_cast<uint*>(s_normed[warp])[lane] = np;
            if (write_global) {
                *reinterpret_cast<uint*>(n_row + k_rel) = np;
            }
            __syncwarp(Q4_FULL_MASK);
            const size_t tile_idx = n_tile_base + static_cast<size_t>(kt_base + kt);
            marlin_dot_k64_1row<BITS, false>(
                s_normed[warp],
                0u,
                down_marlin + tile_idx * W_STRIDE_U4,
                down_sb + tile_idx * 16u,
                lane,
                acc0,
                acc1
            );
            __syncwarp(Q4_FULL_MASK);
        }
    }

    // Pass 3: reduce across the 8 warps and store BF16 down_out[s, row0..row0+16].
    acc0 = reduce_tid4(acc0);
    acc1 = reduce_tid4(acc1);
    if (tid4 == 0u) {
        s_partial[warp][gid] = acc0;
        s_partial[warp][8u + gid] = acc1;
    }
    threadgroup_barrier_all();

    if (warp == 0u && lane < 16u) {
        const uint gr = row0 + lane;
        if (gr < p.N) {
            float tot = (s_partial[0u][lane] + s_partial[1u][lane]) + (s_partial[2u][lane] + s_partial[3u][lane]);
            tot += (s_partial[4u][lane] + s_partial[5u][lane]) + (s_partial[6u][lane] + s_partial[7u][lane]);
            down_out[static_cast<size_t>(s) * static_cast<size_t>(p.N) + gr] = bfloat(tot);
        }
    }
}

// Small-S (S = 1..2) Direct Marlin MoE Gate+Up+SwiGLU GEMV (zero sW SMEM -> 16 CTAs/SM!):
__device__ __forceinline__ void moe_marlin_gemv_gate_up_swiglu_4b_impl(
    const bfloat* __restrict__ x,
    const int* __restrict__ top_idx,
    const uint4* __restrict__ gu_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ inter_out,
    const MarlinMoeParams& p,
    uint3 tgid
) {
    constexpr uint BK = 64u;
    __shared__ float s_g[4u][8u];
    __shared__ float s_u[4u][8u];

    const uint pair_tile = tgid.x;
    const uint k_slot = tgid.y;
    const uint s = tgid.z;
    const uint pair_per_expert = (p.I + 7u) >> 3;
    if (pair_tile >= pair_per_expert || k_slot >= p.top_k || s >= p.S) return;

    const uint slot = s * p.top_k + k_slot;
    const uint expert = static_cast<uint>(top_idx[slot]);
    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint K = p.D;
    const uint k_tiles = K >> 6;
    const size_t tile_base =
        (static_cast<size_t>(expert) * static_cast<size_t>(pair_per_expert) + static_cast<size_t>(pair_tile)) *
        static_cast<size_t>(k_tiles);
    const bfloat* xr = x + static_cast<size_t>(s) * static_cast<size_t>(K);

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint kt = sg_id; kt < k_tiles; kt += 4u) {
        const size_t tile_idx = tile_base + static_cast<size_t>(kt);
        marlin_dot_k64_1row<4>(xr, kt * BK, gu_marlin + tile_idx * 32u, sb_marlin + tile_idx * 16u, lane, g_acc, u_acc);
    }
    g_acc = reduce_tid4(g_acc);
    u_acc = reduce_tid4(u_acc);
    if (tid4 == 0u) {
        s_g[sg_id][gid] = g_acc;
        s_u[sg_id][gid] = u_acc;
    }
    threadgroup_barrier_all();

    if (sg_id == 0u && lane < 8u) {
        const uint gn = pair_tile * 8u + lane;
        if (gn < p.I) {
            const float g = (s_g[0][lane] + s_g[1][lane]) + (s_g[2][lane] + s_g[3][lane]);
            const float u = (s_u[0][lane] + s_u[1][lane]) + (s_u[2][lane] + s_u[3][lane]);
            inter_out[static_cast<size_t>(slot) * static_cast<size_t>(p.I) + gn] = bfloat(q4_silu(g) * u);
        }
    }
}

// Small-S (S = 1..2) Fused Marlin MoE Down + Weighted Sum + Shared Combine GEMV (zero sW SMEM!):
__device__ __forceinline__ void moe_marlin_gemv_down_combine_4b_impl(
    const bfloat* __restrict__ inter,
    const int* __restrict__ top_idx,
    const float* __restrict__ top_weights,
    const uint4* __restrict__ down_marlin,
    const uint* __restrict__ sb_marlin,
    const bfloat* __restrict__ shared_out,
    const bfloat* __restrict__ shared_gate_logit,
    bfloat* __restrict__ block_out,
    const MarlinMoeParams& p,
    uint3 tgid
) {
    constexpr uint BK = 64u;
    __shared__ float s_acc[4u][16u];

    const uint n_tile = tgid.x;
    const uint s = tgid.y;
    const uint n_tiles_expert = (p.D + 15u) >> 4;
    if (n_tile >= n_tiles_expert || s >= p.S) return;

    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint K = p.I;
    const uint k_tiles = K >> 6;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint k_slot = sg_id; k_slot < p.top_k; k_slot += 4u) {
        const uint slot = s * p.top_k + k_slot;
        const uint expert = static_cast<uint>(top_idx[slot]);
        const float wt = top_weights[slot];
        const bfloat* xr = inter + static_cast<size_t>(slot) * static_cast<size_t>(K);
        const size_t tile_base =
            (static_cast<size_t>(expert) * static_cast<size_t>(n_tiles_expert) + static_cast<size_t>(n_tile)) *
            static_cast<size_t>(k_tiles);

        float a0 = 0.0f, a1 = 0.0f;
        for (uint kt = 0u; kt < k_tiles; ++kt) {
            const size_t tile_idx = tile_base + static_cast<size_t>(kt);
            marlin_dot_k64_1row<4>(xr, kt * BK, down_marlin + tile_idx * 32u, sb_marlin + tile_idx * 16u, lane, a0, a1);
        }
        sum0 = fmaf(a0, wt, sum0);
        sum1 = fmaf(a1, wt, sum1);
    }

    sum0 = reduce_tid4(sum0);
    sum1 = reduce_tid4(sum1);
    if (tid4 == 0u) {
        s_acc[sg_id][gid] = sum0;
        s_acc[sg_id][8u + gid] = sum1;
    }
    threadgroup_barrier_all();

    if (sg_id == 0u && lane < 16u) {
        const uint gn = n_tile * 16u + lane;
        if (gn < p.D) {
            const float sg = q4_sigmoid(static_cast<float>(shared_gate_logit[s]));
            const float sh = static_cast<float>(shared_out[static_cast<size_t>(s) * static_cast<size_t>(p.D) + gn]);
            const float routed = (s_acc[0][lane] + s_acc[1][lane]) + (s_acc[2][lane] + s_acc[3][lane]);
            block_out[static_cast<size_t>(s) * static_cast<size_t>(p.D) + gn] = bfloat(fmaf(sg, sh, routed));
        }
    }
}

// -----------------------------------------------------------------------------------------------
// 8. Zero-Split-K Narrow-N Marlin GEMM (`BN=16, BM=16, 4 warps split K in SMEM`, `clade:RFC-132`)
//    Eliminates global `partial` writes, `__threadfence()`, `atomicAdd(done)`, and K-loop CTA
//    barriers on narrow-N projections (`hc.down` N=260, K=8192 -> 68/102/136 CTAs at M=64/96/128).
// -----------------------------------------------------------------------------------------------

template <int BITS, uint WARPS, uint STAGES>
__device__ __forceinline__ void qmm_marlin_bn16_kn_impl(
    const bfloat* __restrict__ x,
    const uint4* __restrict__ w_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ y,
    const MarlinGemmParams& p,
    uint3 tgid
) {
    constexpr uint BM = 16u;
    constexpr uint BN = 16u;
    constexpr uint BK = 64u;
    constexpr uint W_STRIDE_U4 = (BITS == 4) ? 32u : 64u;

    union Bn16KnSmem {
        struct {
            uint4 sA[WARPS][STAGES][2][BM * 4u];
            uint4 sW[WARPS][STAGES][W_STRIDE_U4];
            uint sSB[WARPS][STAGES][16u];
        } pipe;
        float s_red[WARPS][BM][BN];
    };
    __shared__ __align__(16) Bn16KnSmem smem;

    const uint m_block = tgid.y * BM;
    const uint n_tile = tgid.x;
    const uint n_block = n_tile * BN;
    if (m_block >= p.M || n_block >= p.N) {
        return;
    }

    const uint K = p.K;
    const uint k_tiles = K >> 6;
    const uint lane = thread_index_in_simdgroup();
    const uint sg_id = simdgroup_index_in_threadgroup();

    const uint a_r0 = lane >> 3;  // 0..3
    const uint a_c8 = lane & 7u;  // 0..7
    const uint a_ks = a_c8 >> 2;
    const uint a_c4 = a_c8 & 3u;

    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off = mat >> 1;

    const size_t tile_base = static_cast<size_t>(n_tile) * static_cast<size_t>(k_tiles);
    const bool x_aligned16 = ((reinterpret_cast<size_t>(x) & 15u) == 0u);
    const bool y_aligned4 = ((p.N & 1u) == 0u) && ((reinterpret_cast<size_t>(y) & 3u) == 0u);

    float c[1u][2][4] = {{{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}}};

    const uint n_steps = (k_tiles > sg_id) ? (((k_tiles - 1u - sg_id) / WARPS) + 1u) : 0u;
    auto issue_stage = [&](uint stage, uint kt) {
        const uint gk_a = kt * BK + (a_c8 << 3);
        if (x_aligned16) {
#pragma unroll
            for (uint rr = 0u; rr < 4u; ++rr) {
                const uint ar = rr * 4u + a_r0;
                const uint gm = m_block + ar;
                const bool pred = (gm < p.M);
                const bfloat* src =
                    pred ? (x + static_cast<size_t>(gm) * static_cast<size_t>(K) + gk_a) : x;
                q4_cp_async_16(&smem.pipe.sA[sg_id][stage][a_ks][swizzle_c4(ar, a_c4)], src, pred);
            }
        } else {
#pragma unroll
            for (uint rr = 0u; rr < 4u; ++rr) {
                const uint ar = rr * 4u + a_r0;
                const uint gm = m_block + ar;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (gm < p.M) {
                    const uint* up = reinterpret_cast<const uint*>(
                        x + static_cast<size_t>(gm) * static_cast<size_t>(K) + gk_a);
                    v = make_uint4(up[0], up[1], up[2], up[3]);
                }
                smem.pipe.sA[sg_id][stage][a_ks][swizzle_c4(ar, a_c4)] = v;
            }
        }
        const size_t tile_idx = tile_base + static_cast<size_t>(kt);
        cp_async_compressed_w_sb<BITS>(
            smem.pipe.sW[sg_id][stage],
            smem.pipe.sSB[sg_id][stage],
            w_marlin + tile_idx * W_STRIDE_U4,
            sb_marlin + tile_idx * 16u,
            lane,
            true
        );
        q4_cp_async_commit();
    };

    if (n_steps > 0u) {
        const uint pre = min(n_steps, STAGES - 1u);
#pragma unroll
        for (uint i = 0u; i < STAGES - 1u; ++i) {
            if (i < pre) {
                issue_stage(i, sg_id + i * WARPS);
            }
        }
        for (uint step = 0u; step < n_steps; ++step) {
            const uint cur = step % STAGES;
            if (step + 1u < n_steps) {
                if constexpr (STAGES >= 3u) {
                    q4_cp_async_wait1();
                } else {
                    q4_cp_async_wait0();
                }
            } else {
                q4_cp_async_wait0();
            }
            simdgroup_barrier_all();

            if (step + (STAGES - 1u) < n_steps) {
                issue_stage(
                    (step + (STAGES - 1u)) % STAGES,
                    sg_id + (step + (STAGES - 1u)) * WARPS
                );
            }
            marlin_smem_mma_k64<BITS, 1u>(
                smem.pipe.sA[sg_id][cur],
                smem.pipe.sW[sg_id][cur],
                smem.pipe.sSB[sg_id][cur],
                lane,
                a_row_off,
                a_c4_off,
                c
            );
        }
    }

    threadgroup_barrier_all();
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
#pragma unroll
    for (uint ni = 0u; ni < 2u; ++ni) {
        const uint col = ni * 8u + tid4 * 2u;
        smem.s_red[sg_id][gid][col + 0u] = c[0][ni][0];
        smem.s_red[sg_id][gid][col + 1u] = c[0][ni][1];
        smem.s_red[sg_id][gid + 8u][col + 0u] = c[0][ni][2];
        smem.s_red[sg_id][gid + 8u][col + 1u] = c[0][ni][3];
    }
    threadgroup_barrier_all();

    if (sg_id == 0u) {
        auto store_pair = [&](uint r_local, uint col_local, float v0, float v1) {
            const uint gm = m_block + r_local;
            const uint gn = n_block + col_local;
            if (gm >= p.M || gn >= p.N) {
                return;
            }
            bfloat* dst = y + static_cast<size_t>(gm) * static_cast<size_t>(p.N) + gn;
            if (gn + 1u < p.N) {
                const uint packed = q4_f32x2_to_bf16x2(v0, v1);
                if (y_aligned4) {
                    *reinterpret_cast<uint*>(dst) = packed;
                } else {
                    dst[0].bits = static_cast<ushort>(packed & 0xffffu);
                    dst[1].bits = static_cast<ushort>(packed >> 16);
                }
            } else {
                dst[0] = bfloat(v0);
            }
        };
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            const uint col = ni * 8u + tid4 * 2u;
            float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
#pragma unroll
            for (uint w = 0u; w < WARPS; ++w) {
                s00 += smem.s_red[w][gid][col + 0u];
                s01 += smem.s_red[w][gid][col + 1u];
                s10 += smem.s_red[w][gid + 8u][col + 0u];
                s11 += smem.s_red[w][gid + 8u][col + 1u];
            }
            store_pair(gid, col, s00, s01);
            store_pair(gid + 8u, col, s10, s11);
        }
    }
}

#endif  // __CUDA_ARCH__ >= 800

}  // namespace marlin_detail

// -----------------------------------------------------------------------------------------------
// Entry points
// -----------------------------------------------------------------------------------------------

Q4_KERNEL marlin_repack_4b(
    Q4_GRID_PARAM,
    const uchar* __restrict__ w_q,
    const bfloat* __restrict__ scales,
    const bfloat* __restrict__ biases,
    uint4* __restrict__ out_w,
    uint* __restrict__ out_sb,
    const marlin_detail::MarlinRepackParams p
) {
    (void)q4_threads_per_grid;
    const uint3 tg = threadgroup_position_in_grid();
    marlin_detail::repack_4b_tile(w_q, scales, biases, out_w, out_sb, tg.x, tg.y, tg.z, p.N, p.K,
                                  marlin_detail::ctz_u32(p.G));
}

Q4_KERNEL marlin_repack_8b(
    Q4_GRID_PARAM,
    const uchar* __restrict__ w_q,
    const bfloat* __restrict__ scales,
    const bfloat* __restrict__ biases,
    uint4* __restrict__ out_w,
    uint* __restrict__ out_sb,
    const marlin_detail::MarlinRepackParams p
) {
    (void)q4_threads_per_grid;
    const uint3 tg = threadgroup_position_in_grid();
    marlin_detail::repack_8b_tile(w_q, scales, biases, out_w, out_sb, tg.x, tg.y, tg.z, p.N, p.K,
                                  marlin_detail::ctz_u32(p.G));
}

Q4_KERNEL marlin_repack_6b_to_8b(
    Q4_GRID_PARAM,
    const uchar* __restrict__ w_q,
    const bfloat* __restrict__ scales,
    const bfloat* __restrict__ biases,
    uint4* __restrict__ out_w,
    uint* __restrict__ out_sb,
    const marlin_detail::MarlinRepackParams p
) {
    (void)q4_threads_per_grid;
    const uint3 tg = threadgroup_position_in_grid();
    marlin_detail::repack_6b_to_8b_tile(w_q, scales, biases, out_w, out_sb, tg.x, tg.y, tg.z, p.N, p.K,
                                        marlin_detail::ctz_u32(p.G));
}

Q4_KERNEL marlin_repack_gate_up_4b(
    Q4_GRID_PARAM,
    const uchar* __restrict__ gate_w,
    const bfloat* __restrict__ gate_s,
    const bfloat* __restrict__ gate_b,
    const uchar* __restrict__ up_w,
    const bfloat* __restrict__ up_s,
    const bfloat* __restrict__ up_b,
    uint4* __restrict__ out_w,
    uint* __restrict__ out_sb,
    const marlin_detail::MarlinRepackParams p
) {
    (void)q4_threads_per_grid;
    const uint3 tg = threadgroup_position_in_grid();
    marlin_detail::repack_gate_up_tile<4>(gate_w, gate_s, gate_b, up_w, up_s, up_b, out_w, out_sb,
                                          tg.x, tg.y, tg.z, p.N, p.K, marlin_detail::ctz_u32(p.G));
}

Q4_KERNEL marlin_repack_gate_up_8b(
    Q4_GRID_PARAM,
    const uchar* __restrict__ gate_w,
    const bfloat* __restrict__ gate_s,
    const bfloat* __restrict__ gate_b,
    const uchar* __restrict__ up_w,
    const bfloat* __restrict__ up_s,
    const bfloat* __restrict__ up_b,
    uint4* __restrict__ out_w,
    uint* __restrict__ out_sb,
    const marlin_detail::MarlinRepackParams p
) {
    (void)q4_threads_per_grid;
    const uint3 tg = threadgroup_position_in_grid();
    marlin_detail::repack_gate_up_tile<8>(gate_w, gate_s, gate_b, up_w, up_s, up_b, out_w, out_sb,
                                          tg.x, tg.y, tg.z, p.N, p.K, marlin_detail::ctz_u32(p.G));
}

#define MARLIN_GEMM_ARGS                                                                               \
    Q4_GRID_PARAM, const bfloat* __restrict__ x, const uint4* __restrict__ w_marlin,                   \
        const uint* __restrict__ sb_marlin, bfloat* __restrict__ y, float* __restrict__ partial,       \
        uint* __restrict__ done, const marlin_detail::MarlinGemmParams p

#define MARLIN_HC_UP_ARGS                                                                              \
    Q4_GRID_PARAM, const bfloat* __restrict__ down, const bfloat* __restrict__ normed,                 \
        const uint4* __restrict__ up_marlin, const uint* __restrict__ up_sb,                           \
        bfloat* __restrict__ mixed_out, bfloat* __restrict__ inject_out,                               \
        const marlin_detail::MarlinHcUpParams p

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

Q4_KERNEL_BOUNDS(128, 6) qmm_marlin16_4b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_impl<4, 16u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 4) qmm_marlin32_4b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_impl<4, 32u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 4) qmm_marlin48_4b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_impl<4, 48u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 4) qmm_marlin16_8b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_impl<8, 16u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 4) qmm_marlin32_8b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_impl<8, 32u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}

Q4_KERNEL_BOUNDS(128, 6) qmm_marlin_swiglu16_4b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_impl<4, 16u, true>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 4) qmm_marlin_swiglu32_4b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_impl<4, 32u, true>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 4) qmm_marlin_swiglu16_8b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_impl<8, 16u, true>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 4) qmm_marlin_swiglu32_8b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_impl<8, 32u, true>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}

Q4_KERNEL_BOUNDS(128, 4) hc_up_post_mix_marlin16_4b(MARLIN_HC_UP_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::hc_up_post_mix_marlin_impl<4, 16u>(down, normed, up_marlin, up_sb, mixed_out, inject_out, p,
                                                      threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 4) hc_up_post_mix_marlin32_4b(MARLIN_HC_UP_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::hc_up_post_mix_marlin_impl<4, 32u>(down, normed, up_marlin, up_sb, mixed_out, inject_out, p,
                                                      threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 4) hc_up_post_mix_marlin16_8b(MARLIN_HC_UP_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::hc_up_post_mix_marlin_impl<8, 16u>(down, normed, up_marlin, up_sb, mixed_out, inject_out, p,
                                                      threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 4) hc_up_post_mix_marlin32_8b(MARLIN_HC_UP_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::hc_up_post_mix_marlin_impl<8, 32u>(down, normed, up_marlin, up_sb, mixed_out, inject_out, p,
                                                      threadgroup_position_in_grid());
}

Q4_KERNEL moe_build_marlin_tasks_native(
    Q4_GRID_PARAM,
    const int* __restrict__ top_idx,
    uint* __restrict__ expert_offsets,
    uint* __restrict__ sorted_slots,
    uint2* __restrict__ tasks,
    uint* __restrict__ tasks_meta,
    const marlin_detail::MarlinMoeParams p
) {
    (void)q4_threads_per_grid;
    (void)q4_block_offset;
    marlin_detail::build_marlin_tasks_impl(top_idx, expert_offsets, sorted_slots, tasks, tasks_meta, p);
}

Q4_KERNEL_BOUNDS(128, 6) moe_marlin_gate_up_swiglu_4b(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ x,
    const uint* __restrict__ sorted_slots,
    const uint2* __restrict__ tasks,
    const uint* __restrict__ tasks_meta,
    const uint4* __restrict__ gu_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ inter_out,
    const marlin_detail::MarlinMoeParams p
) {
    (void)q4_threads_per_grid;
    marlin_detail::moe_marlin_gate_up_swiglu_4b_impl(x, sorted_slots, tasks, tasks_meta, gu_marlin, sb_marlin,
                                                     inter_out, p, threadgroup_position_in_grid().x);
}

Q4_KERNEL_BOUNDS(128, 6) moe_marlin_down_4b(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ inter,
    const uint* __restrict__ sorted_slots,
    const float* __restrict__ top_weights,
    const uint2* __restrict__ tasks,
    const uint* __restrict__ tasks_meta,
    const uint4* __restrict__ down_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ expert_out,
    const marlin_detail::MarlinMoeParams p
) {
    (void)q4_threads_per_grid;
    marlin_detail::moe_marlin_down_4b_impl(inter, sorted_slots, top_weights, tasks, tasks_meta, down_marlin,
                                           sb_marlin, expert_out, p, threadgroup_position_in_grid().x);
}

Q4_KERNEL_BOUNDS(128, 6) moe_marlin_down_f32_4b(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ inter,
    const uint* __restrict__ sorted_slots,
    const float* __restrict__ top_weights,
    const uint2* __restrict__ tasks,
    const uint* __restrict__ tasks_meta,
    const uint4* __restrict__ down_marlin,
    const uint* __restrict__ sb_marlin,
    float* __restrict__ accum_f32,
    const marlin_detail::MarlinMoeParams p
) {
    (void)q4_threads_per_grid;
    marlin_detail::moe_marlin_down_f32_4b_impl(inter, sorted_slots, top_weights, tasks, tasks_meta, down_marlin,
                                               sb_marlin, accum_f32, p, threadgroup_position_in_grid().x);
}

Q4_KERNEL_BOUNDS(128, 8) moe_marlin_gate_up_small_4b(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ x,
    const uint* __restrict__ sorted_slots,
    const uint2* __restrict__ tasks,
    const uint* __restrict__ tasks_meta,
    const uint4* __restrict__ gu_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ inter_out,
    const marlin_detail::MarlinMoeParams p
) {
    (void)q4_threads_per_grid;
    marlin_detail::moe_marlin_gate_up_small_4b_impl(x, sorted_slots, tasks, tasks_meta, gu_marlin, sb_marlin,
                                                    inter_out, p, threadgroup_position_in_grid().x);
}

Q4_KERNEL_BOUNDS(128, 8) moe_marlin_down_small_f32_4b(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ inter,
    const uint* __restrict__ sorted_slots,
    const float* __restrict__ top_weights,
    const uint2* __restrict__ tasks,
    const uint* __restrict__ tasks_meta,
    const uint4* __restrict__ down_marlin,
    const uint* __restrict__ sb_marlin,
    float* __restrict__ accum_f32,
    const marlin_detail::MarlinMoeParams p
) {
    (void)q4_threads_per_grid;
    marlin_detail::moe_marlin_down_small_f32_4b_impl(inter, sorted_slots, top_weights, tasks, tasks_meta, down_marlin,
                                                     sb_marlin, accum_f32, p, threadgroup_position_in_grid().x);
}

// Seeds L2-hot FP32 `[S, D]` MoE accumulator with `sigmoid(shared_gate_logit[s]) * shared_out[s, d]`.
// Runs concurrently with `moe_marlin_gate_up_*` (zero wall-time overhead!).
Q4_KERNEL moe_seed_accum_f32_native(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ shared_out,
    const bfloat* __restrict__ shared_gate_logit,
    float* __restrict__ accum_f32,
    const marlin_detail::MarlinMoeParams p
) {
    if (!q4_in_grid(q4_threads_per_grid)) return;
    const uint3 gid = thread_position_in_grid();
    const uint d4 = p.D >> 2;
    const uint i = gid.x;
    const uint s = gid.y;
    if (i >= d4 || s >= p.S) return;
    const float sg = q4_sigmoid(static_cast<float>(shared_gate_logit[s]));
    const size_t base = static_cast<size_t>(s) * static_cast<size_t>(p.D) + static_cast<size_t>(i) * 4u;
    const uint2 sh2 = __ldg(reinterpret_cast<const uint2*>(shared_out + base));
    const float x0 = __uint_as_float(sh2.x << 16);
    const float x1 = __uint_as_float(sh2.x & 0xffff0000u);
    const float x2 = __uint_as_float(sh2.y << 16);
    const float x3 = __uint_as_float(sh2.y & 0xffff0000u);
    *reinterpret_cast<float4*>(accum_f32 + base) = make_float4(x0 * sg, x1 * sg, x2 * sg, x3 * sg);
}

Q4_KERNEL_BOUNDS(64, 8) qmm_marlin_bn32_16_4b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_bn32_impl<4, 16u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(64, 6) qmm_marlin_bn32_32_4b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_bn32_impl<4, 32u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(64, 8) qmm_marlin_bn32_16_8b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_bn32_impl<8, 16u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(64, 6) qmm_marlin_bn32_32_8b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmm_marlin_bn32_impl<8, 32u>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(256, 2) qmm_marlin_bn16_k4_4b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    (void)partial;
    (void)done;
    marlin_detail::qmm_marlin_bn16_kn_impl<4, 8u, 2u>(x, w_marlin, sb_marlin, y, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 4) qmm_marlin_bn16_k4_8b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    (void)partial;
    (void)done;
    marlin_detail::qmm_marlin_bn16_kn_impl<8, 4u, 3u>(x, w_marlin, sb_marlin, y, p, threadgroup_position_in_grid());
}

Q4_KERNEL_BOUNDS(128, 6) qmv_marlin_4b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmv_marlin_impl<4, false>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 6) qmv_marlin_8b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmv_marlin_impl<8, false>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 6) qmv_marlin_swiglu_4b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmv_marlin_impl<4, true>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 6) qmv_marlin_swiglu_8b(MARLIN_GEMM_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::qmv_marlin_impl<8, true>(x, w_marlin, sb_marlin, y, partial, done, p, threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 6) hc_up_post_mix_marlin_gemv_4b(MARLIN_HC_UP_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::hc_up_post_mix_marlin_gemv_impl<4>(down, normed, up_marlin, up_sb, mixed_out, inject_out, p,
                                                      threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 6) hc_up_post_mix_marlin_gemv_8b(MARLIN_HC_UP_ARGS) {
    (void)q4_threads_per_grid;
    marlin_detail::hc_up_post_mix_marlin_gemv_impl<8>(down, normed, up_marlin, up_sb, mixed_out, inject_out, p,
                                                      threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(256, 4) hc_inject_norm_down_marlin_4b(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ h_in,
    bfloat* __restrict__ h_out,
    const void* __restrict__ prev_x,
    const bfloat* __restrict__ inject,
    const bfloat* __restrict__ w_norm,
    bfloat* __restrict__ normed_out,
    const uint4* __restrict__ down_marlin,
    const uint* __restrict__ down_sb,
    bfloat* __restrict__ down_out,
    const marlin_detail::MarlinHcInjectNormDownParams p
) {
    (void)q4_threads_per_grid;
    marlin_detail::hc_inject_norm_down_marlin_impl<4>(
        h_in, h_out, prev_x, inject, w_norm, normed_out, down_marlin, down_sb, down_out, p,
        threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(256, 4) hc_inject_norm_down_marlin_8b(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ h_in,
    bfloat* __restrict__ h_out,
    const void* __restrict__ prev_x,
    const bfloat* __restrict__ inject,
    const bfloat* __restrict__ w_norm,
    bfloat* __restrict__ normed_out,
    const uint4* __restrict__ down_marlin,
    const uint* __restrict__ down_sb,
    bfloat* __restrict__ down_out,
    const marlin_detail::MarlinHcInjectNormDownParams p
) {
    (void)q4_threads_per_grid;
    marlin_detail::hc_inject_norm_down_marlin_impl<8>(
        h_in, h_out, prev_x, inject, w_norm, normed_out, down_marlin, down_sb, down_out, p,
        threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 6) moe_marlin_gemv_gate_up_swiglu_4b(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ x,
    const int* __restrict__ top_idx,
    const uint4* __restrict__ gu_marlin,
    const uint* __restrict__ sb_marlin,
    bfloat* __restrict__ inter_out,
    const marlin_detail::MarlinMoeParams p
) {
    (void)q4_threads_per_grid;
    marlin_detail::moe_marlin_gemv_gate_up_swiglu_4b_impl(x, top_idx, gu_marlin, sb_marlin, inter_out, p,
                                                          threadgroup_position_in_grid());
}
Q4_KERNEL_BOUNDS(128, 6) moe_marlin_gemv_down_combine_4b(
    Q4_GRID_PARAM,
    const bfloat* __restrict__ inter,
    const int* __restrict__ top_idx,
    const float* __restrict__ top_weights,
    const uint4* __restrict__ down_marlin,
    const uint* __restrict__ sb_marlin,
    const bfloat* __restrict__ shared_out,
    const bfloat* __restrict__ shared_gate_logit,
    bfloat* __restrict__ block_out,
    const marlin_detail::MarlinMoeParams p
) {
    (void)q4_threads_per_grid;
    marlin_detail::moe_marlin_gemv_down_combine_4b_impl(inter, top_idx, top_weights, down_marlin, sb_marlin,
                                                        shared_out, shared_gate_logit, block_out, p,
                                                        threadgroup_position_in_grid());
}

#else
#define MARLIN_STUB_GEMM(NAME) \
    Q4_KERNEL NAME(MARLIN_GEMM_ARGS) { (void)q4_threads_per_grid; (void)q4_block_offset; (void)x; (void)w_marlin; (void)sb_marlin; (void)y; (void)partial; (void)done; (void)p; }
#define MARLIN_STUB_HC(NAME) \
    Q4_KERNEL NAME(MARLIN_HC_UP_ARGS) { (void)q4_threads_per_grid; (void)q4_block_offset; (void)down; (void)normed; (void)up_marlin; (void)up_sb; (void)mixed_out; (void)inject_out; (void)p; }

MARLIN_STUB_GEMM(qmm_marlin16_4b)
MARLIN_STUB_GEMM(qmm_marlin32_4b)
MARLIN_STUB_GEMM(qmm_marlin48_4b)
MARLIN_STUB_GEMM(qmm_marlin16_8b)
MARLIN_STUB_GEMM(qmm_marlin32_8b)
MARLIN_STUB_GEMM(qmm_marlin_swiglu16_4b)
MARLIN_STUB_GEMM(qmm_marlin_swiglu32_4b)
MARLIN_STUB_GEMM(qmm_marlin_swiglu16_8b)
MARLIN_STUB_GEMM(qmm_marlin_swiglu32_8b)
MARLIN_STUB_HC(hc_up_post_mix_marlin16_4b)
MARLIN_STUB_HC(hc_up_post_mix_marlin32_4b)
MARLIN_STUB_HC(hc_up_post_mix_marlin16_8b)
MARLIN_STUB_HC(hc_up_post_mix_marlin32_8b)
MARLIN_STUB_GEMM(qmm_marlin_bn32_16_4b)
MARLIN_STUB_GEMM(qmm_marlin_bn32_32_4b)
MARLIN_STUB_GEMM(qmm_marlin_bn32_16_8b)
MARLIN_STUB_GEMM(qmm_marlin_bn32_32_8b)
MARLIN_STUB_GEMM(qmm_marlin_bn16_k4_4b)
MARLIN_STUB_GEMM(qmm_marlin_bn16_k4_8b)
MARLIN_STUB_GEMM(qmv_marlin_4b)
MARLIN_STUB_GEMM(qmv_marlin_8b)
MARLIN_STUB_GEMM(qmv_marlin_swiglu_4b)
MARLIN_STUB_GEMM(qmv_marlin_swiglu_8b)
MARLIN_STUB_HC(hc_up_post_mix_marlin_gemv_4b)
MARLIN_STUB_HC(hc_up_post_mix_marlin_gemv_8b)

#define MARLIN_STUB_HC_INJ(NAME) \
    Q4_KERNEL NAME(Q4_GRID_PARAM, const bfloat* __restrict__, bfloat* __restrict__, const void* __restrict__, const bfloat* __restrict__, const bfloat* __restrict__, bfloat* __restrict__, const uint4* __restrict__, const uint* __restrict__, bfloat* __restrict__, const marlin_detail::MarlinHcInjectNormDownParams) { (void)q4_threads_per_grid; (void)q4_block_offset; }
#define MARLIN_STUB_MOE_GU(NAME) \
    Q4_KERNEL NAME(Q4_GRID_PARAM, const bfloat* __restrict__, const uint* __restrict__, const uint2* __restrict__, const uint* __restrict__, const uint4* __restrict__, const uint* __restrict__, bfloat* __restrict__, const marlin_detail::MarlinMoeParams) { (void)q4_threads_per_grid; (void)q4_block_offset; }
#define MARLIN_STUB_MOE_DN(NAME, OUT_T) \
    Q4_KERNEL NAME(Q4_GRID_PARAM, const bfloat* __restrict__, const uint* __restrict__, const float* __restrict__, const uint2* __restrict__, const uint* __restrict__, const uint4* __restrict__, const uint* __restrict__, OUT_T* __restrict__, const marlin_detail::MarlinMoeParams) { (void)q4_threads_per_grid; (void)q4_block_offset; }

MARLIN_STUB_HC_INJ(hc_inject_norm_down_marlin_4b)
MARLIN_STUB_HC_INJ(hc_inject_norm_down_marlin_8b)
Q4_KERNEL moe_marlin_gemv_gate_up_swiglu_4b(Q4_GRID_PARAM, const bfloat* __restrict__, const int* __restrict__, const uint4* __restrict__, const uint* __restrict__, bfloat* __restrict__, const marlin_detail::MarlinMoeParams) { (void)q4_threads_per_grid; (void)q4_block_offset; }
Q4_KERNEL moe_marlin_gemv_down_combine_4b(Q4_GRID_PARAM, const bfloat* __restrict__, const int* __restrict__, const float* __restrict__, const uint4* __restrict__, const uint* __restrict__, const bfloat* __restrict__, const bfloat* __restrict__, bfloat* __restrict__, const marlin_detail::MarlinMoeParams) { (void)q4_threads_per_grid; (void)q4_block_offset; }
Q4_KERNEL moe_build_marlin_tasks_native(Q4_GRID_PARAM, const int* __restrict__, uint* __restrict__, uint* __restrict__, uint2* __restrict__, uint* __restrict__, const marlin_detail::MarlinMoeParams) { (void)q4_threads_per_grid; (void)q4_block_offset; }
MARLIN_STUB_MOE_GU(moe_marlin_gate_up_swiglu_4b)
MARLIN_STUB_MOE_DN(moe_marlin_down_4b, bfloat)
MARLIN_STUB_MOE_DN(moe_marlin_down_f32_4b, float)
MARLIN_STUB_MOE_GU(moe_marlin_gate_up_small_4b)
MARLIN_STUB_MOE_DN(moe_marlin_down_small_f32_4b, float)
Q4_KERNEL moe_seed_accum_f32_native(Q4_GRID_PARAM, const bfloat* __restrict__, const bfloat* __restrict__, float* __restrict__, const marlin_detail::MarlinMoeParams) { (void)q4_threads_per_grid; (void)q4_block_offset; }

#undef MARLIN_STUB_MOE_DN
#undef MARLIN_STUB_MOE_GU
#undef MARLIN_STUB_HC_INJ
#undef MARLIN_STUB_HC
#undef MARLIN_STUB_GEMM
#endif

#undef MARLIN_HC_UP_ARGS
#undef MARLIN_GEMM_ARGS
