#include "common.cuh"

// ============================================================================
// Unlimited-SVG Dense BF16 GEMV/GEMM & Affine Q8/Q4 Quantization/Matvec/Matmul
//
// SM80+ High-Throughput Implementation:
// - bf16_gemm:      128x64x32, 3-stage cp.async, single __syncthreads(), ldmatrix.x4
// - bf16_gemm_small: 32x64x32, 2-stage cp.async, ldmatrix.x4 (5 <= M < 64)
// - qmm_affine_{8b,4b}: 128x64x32, 3-stage cp.async, vectorized dequant, ldmatrix.x4
// - qmm_affine_{8b,4b}_small: 32x64x32, vectorized dequant, ldmatrix.x4 (5 <= M < 64)
// - qmv_affine_{8b,4b}: parallel-across-groups uint4/uint2 loads (100% active lanes)
// ============================================================================

struct DenseParams {
    uint M;
    uint N;
    uint K;
    uint has_bias;
};

struct QuantParams {
    uint M;
    uint N;
    uint K;
    uint G; // group size (64)
};

struct RequantParams {
    uint rows;
    uint cols; // multiple of 64
};

namespace usvg_dense_detail {

__device__ __forceinline__ uint swizzle_c4(uint r, uint c4) {
    return (r << 2) | (c4 ^ ((r >> 1) & 3u));
}

__device__ __forceinline__ uint pack_f32x2_bf16(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return tensa_f32x2_to_bf16x2(lo, hi);
#else
    return static_cast<uint>(f32_to_bf16(lo)) | (static_cast<uint>(f32_to_bf16(hi)) << 16);
#endif
}

__device__ __forceinline__ void load_bf16x8(
    const bf16_t* p,
    float& v0, float& v1, float& v2, float& v3,
    float& v4, float& v5, float& v6, float& v7
) {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(p));
    v0 = bf16_to_f32(raw.x & 0xffffu); v1 = bf16_to_f32(raw.x >> 16);
    v2 = bf16_to_f32(raw.y & 0xffffu); v3 = bf16_to_f32(raw.y >> 16);
    v4 = bf16_to_f32(raw.z & 0xffffu); v5 = bf16_to_f32(raw.z >> 16);
    v6 = bf16_to_f32(raw.w & 0xffffu); v7 = bf16_to_f32(raw.w >> 16);
}

__device__ __forceinline__ void load_bf16_row_scalar_to_u4(
    uint4* dst,
    const bf16_t* row_ptr,
    uint k_start,
    uint k_dim,
    bool row_valid
) {
    ushort tmp[8];
    if (row_valid) {
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            uint gk = k_start + i;
            tmp[i] = (gk < k_dim) ? __ldg(row_ptr + gk) : 0u;
        }
    } else {
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) tmp[i] = 0u;
    }
    *dst = *reinterpret_cast<const uint4*>(tmp);
}

template <int BITS>
__device__ __forceinline__ uint4 dequant_8_g64_to_u4(
    const uchar* w_row,
    const bf16_t* s_row,
    const bf16_t* b_row,
    uint gk,
    uint k_dim
) {
    if (gk + 8u <= k_dim) {
        const uint g = gk >> 6;
        const float sc = bf16_to_f32(__ldg(s_row + g));
        const float zr = bf16_to_f32(__ldg(b_row + g));
        if constexpr (BITS == 8) {
            const uint2 p = __ldg(reinterpret_cast<const uint2*>(w_row + gk));
            return make_uint4(
                pack_f32x2_bf16(fmaf(float(p.x & 0xffu), sc, zr), fmaf(float((p.x >> 8) & 0xffu), sc, zr)),
                pack_f32x2_bf16(fmaf(float((p.x >> 16) & 0xffu), sc, zr), fmaf(float(p.x >> 24), sc, zr)),
                pack_f32x2_bf16(fmaf(float(p.y & 0xffu), sc, zr), fmaf(float((p.y >> 8) & 0xffu), sc, zr)),
                pack_f32x2_bf16(fmaf(float((p.y >> 16) & 0xffu), sc, zr), fmaf(float(p.y >> 24), sc, zr))
            );
        } else {
            const uint p = __ldg(reinterpret_cast<const uint*>(w_row + (gk >> 1)));
            return make_uint4(
                pack_f32x2_bf16(fmaf(float(p & 0xFu), sc, zr), fmaf(float((p >> 4) & 0xFu), sc, zr)),
                pack_f32x2_bf16(fmaf(float((p >> 8) & 0xFu), sc, zr), fmaf(float((p >> 12) & 0xFu), sc, zr)),
                pack_f32x2_bf16(fmaf(float((p >> 16) & 0xFu), sc, zr), fmaf(float((p >> 20) & 0xFu), sc, zr)),
                pack_f32x2_bf16(fmaf(float((p >> 24) & 0xFu), sc, zr), fmaf(float((p >> 28) & 0xFu), sc, zr))
            );
        }
    }
    ushort out[8];
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        uint idx = gk + i;
        if (idx < k_dim) {
            uint g = idx >> 6;
            float sc = bf16_to_f32(__ldg(s_row + g));
            float zr = bf16_to_f32(__ldg(b_row + g));
            if constexpr (BITS == 8) {
                out[i] = f32_to_bf16(fmaf(float(__ldg(w_row + idx)), sc, zr));
            } else {
                uchar pv = __ldg(w_row + (idx >> 1));
                uint q = ((idx & 1u) == 0u) ? (pv & 0xFu) : (pv >> 4);
                out[i] = f32_to_bf16(fmaf(float(q), sc, zr));
            }
        } else {
            out[i] = 0u;
        }
    }
    return *reinterpret_cast<const uint4*>(out);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <int M_TILES>
__device__ __forceinline__ void mma_warp_k32(
    const uint4* sA,
    const uint4* sB,
    uint warp_m_row,
    uint warp_n_row,
    uint lane,
    float (&c)[M_TILES][4][4]
) {
    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off  = mat >> 1;
    const uint b_row_off = lane8 + ((mat >> 1) << 3);
    const uint b_c4_off  = mat & 1u;

    uint a_cur[M_TILES][4];
    uint b0_cur[4], b1_cur[4];
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        tensa_ldmatrix_x4(a_cur[mi], sA + swizzle_c4(warp_m_row + static_cast<uint>(mi) * 16u + a_row_off, a_c4_off));
    }
    tensa_ldmatrix_x4(b0_cur, sB + swizzle_c4(warp_n_row + 0u  + b_row_off, b_c4_off));
    tensa_ldmatrix_x4(b1_cur, sB + swizzle_c4(warp_n_row + 16u + b_row_off, b_c4_off));

    uint a_nxt[M_TILES][4];
    uint b0_nxt[4], b1_nxt[4];
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        tensa_ldmatrix_x4(a_nxt[mi], sA + swizzle_c4(warp_m_row + static_cast<uint>(mi) * 16u + a_row_off, 2u + a_c4_off));
    }
    tensa_ldmatrix_x4(b0_nxt, sB + swizzle_c4(warp_n_row + 0u  + b_row_off, 2u + b_c4_off));
    tensa_ldmatrix_x4(b1_nxt, sB + swizzle_c4(warp_n_row + 16u + b_row_off, 2u + b_c4_off));

    {
        const uint b0[2] = {b0_cur[0], b0_cur[1]};
        const uint b1[2] = {b0_cur[2], b0_cur[3]};
        const uint b2[2] = {b1_cur[0], b1_cur[1]};
        const uint b3[2] = {b1_cur[2], b1_cur[3]};
#pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            tensa_mma_m16n8k16_bf16(c[mi][0], a_cur[mi], b0, c[mi][0]);
            tensa_mma_m16n8k16_bf16(c[mi][1], a_cur[mi], b1, c[mi][1]);
            tensa_mma_m16n8k16_bf16(c[mi][2], a_cur[mi], b2, c[mi][2]);
            tensa_mma_m16n8k16_bf16(c[mi][3], a_cur[mi], b3, c[mi][3]);
        }
    }
    {
        const uint b0[2] = {b0_nxt[0], b0_nxt[1]};
        const uint b1[2] = {b0_nxt[2], b0_nxt[3]};
        const uint b2[2] = {b1_nxt[0], b1_nxt[1]};
        const uint b3[2] = {b1_nxt[2], b1_nxt[3]};
#pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            tensa_mma_m16n8k16_bf16(c[mi][0], a_nxt[mi], b0, c[mi][0]);
            tensa_mma_m16n8k16_bf16(c[mi][1], a_nxt[mi], b1, c[mi][1]);
            tensa_mma_m16n8k16_bf16(c[mi][2], a_nxt[mi], b2, c[mi][2]);
            tensa_mma_m16n8k16_bf16(c[mi][3], a_nxt[mi], b3, c[mi][3]);
        }
    }
}

template <int M_TILES>
__device__ __forceinline__ void store_warp_mma_bf16(
    bf16_t* y,
    const bf16_t* bias,
    uint row0,
    uint col0,
    uint warp_m_row,
    uint warp_n_row,
    uint m_dim,
    uint n_dim,
    uint has_bias,
    uint lane,
    const float (&c)[M_TILES][4][4]
) {
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const bool aligned_pairs = ((n_dim & 1u) == 0u) && ((reinterpret_cast<size_t>(y) & 3u) == 0u);
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        const uint r0 = row0 + warp_m_row + static_cast<uint>(mi) * 16u + gid;
        const uint r1 = r0 + 8u;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint cc = col0 + warp_n_row + static_cast<uint>(ni) * 8u + tid4 * 2u;
            if (cc + 1u < n_dim) {
                float b0 = (has_bias != 0u) ? bf16_to_f32(__ldg(bias + cc)) : 0.0f;
                float b1 = (has_bias != 0u) ? bf16_to_f32(__ldg(bias + cc + 1u)) : 0.0f;
                if (r0 < m_dim) {
                    const uint packed = tensa_f32x2_to_bf16x2(c[mi][ni][0] + b0, c[mi][ni][1] + b1);
                    bf16_t* dst = y + static_cast<ulong>(r0) * static_cast<ulong>(n_dim) + cc;
                    if (aligned_pairs) *reinterpret_cast<uint*>(dst) = packed;
                    else { dst[0] = packed & 0xffffu; dst[1] = packed >> 16; }
                }
                if (r1 < m_dim) {
                    const uint packed = tensa_f32x2_to_bf16x2(c[mi][ni][2] + b0, c[mi][ni][3] + b1);
                    bf16_t* dst = y + static_cast<ulong>(r1) * static_cast<ulong>(n_dim) + cc;
                    if (aligned_pairs) *reinterpret_cast<uint*>(dst) = packed;
                    else { dst[0] = packed & 0xffffu; dst[1] = packed >> 16; }
                }
            } else if (cc < n_dim) {
                float b0 = (has_bias != 0u) ? bf16_to_f32(__ldg(bias + cc)) : 0.0f;
                if (r0 < m_dim) y[static_cast<ulong>(r0) * static_cast<ulong>(n_dim) + cc] = f32_to_bf16(c[mi][ni][0] + b0);
                if (r1 < m_dim) y[static_cast<ulong>(r1) * static_cast<ulong>(n_dim) + cc] = f32_to_bf16(c[mi][ni][2] + b0);
            }
        }
    }
}
#endif

}  // namespace usvg_dense_detail

// ---------------------------------------------------------------------------
// 1. High-bandwidth BF16 GEMV: Y[M, N] = X[M, K] @ W[N, K]^T (+ bias[N])
//    Grid (threads): (32, ceil(N / 4), M), Block: (32, 1..4, 1).
// ---------------------------------------------------------------------------

TENSA_KERNEL_BOUNDS(128, 4) bf16_gemv(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const bf16_t* W,
    const bf16_t* bias,
    bf16_t* Y,
    DenseParams p
) {
    constexpr uint NR = 4u;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint n0 = gid.y * NR;
    const uint m = gid.z;
    if (n0 >= p.N || m >= p.M) return;

    const bf16_t* xm = X + static_cast<ulong>(m) * static_cast<ulong>(p.K);
    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    const bf16_t* w_rows[NR];
#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        w_rows[r] = W + static_cast<ulong>(min(n0 + r, p.N - 1u)) * static_cast<ulong>(p.K);
    }

    const bool vec8 = ((p.K & 7u) == 0u)
        && ((reinterpret_cast<size_t>(xm) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w_rows[0]) & 15u) == 0u);
    const uint k_vec_end = vec8 ? ((p.K / 256u) * 256u) : 0u;

    for (uint k = lane * 8u; k < k_vec_end; k += 256u) {
        float xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7;
        usvg_dense_detail::load_bf16x8(xm + k, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7);
#pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            float wv0, wv1, wv2, wv3, wv4, wv5, wv6, wv7;
            usvg_dense_detail::load_bf16x8(w_rows[r] + k, wv0, wv1, wv2, wv3, wv4, wv5, wv6, wv7);
            acc[r] = fmaf(xv0, wv0, fmaf(xv1, wv1, fmaf(xv2, wv2,
                     fmaf(xv3, wv3, fmaf(xv4, wv4, fmaf(xv5, wv5,
                     fmaf(xv6, wv6, fmaf(xv7, wv7, acc[r]))))))));
        }
    }

    for (uint k = k_vec_end + lane; k < p.K; k += 32u) {
        const float xv = bf16_to_f32(__ldg(xm + k));
#pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            acc[r] = fmaf(xv, bf16_to_f32(__ldg(w_rows[r] + k)), acc[r]);
        }
    }

#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        float val = simd_sum(acc[r]);
        const uint n = n0 + r;
        if (lane == 0u && n < p.N) {
            if (p.has_bias != 0u) val += bf16_to_f32(bias[n]);
            Y[static_cast<ulong>(m) * static_cast<ulong>(p.N) + static_cast<ulong>(n)] = f32_to_bf16(val);
        }
    }
}

// ---------------------------------------------------------------------------
// 2a. Dense BF16 Tensor Core GEMM (M >= 64): 128x64x32, 8 warps = 256 threads,
//     3-stage cp.async + single __syncthreads() + ldmatrix.x4.
//     Grid: (ceil(N / 64), ceil(M / 128), 1), Block: (256, 1, 1).
// ---------------------------------------------------------------------------

TENSA_KERNEL_BOUNDS(256, 2) bf16_gemm(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const bf16_t* W,
    const bf16_t* bias,
    bf16_t* Y,
    DenseParams p
) {
    constexpr uint BM = 128u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= p.M || col0 >= p.N) return;

    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const bool x_vec = ((p.K & 7u) == 0u) && ((reinterpret_cast<size_t>(X) & 15u) == 0u);
    const bool w_vec = ((p.K & 7u) == 0u) && ((reinterpret_cast<size_t>(W) & 15u) == 0u);
    const uint r_load = tid >> 2;   // 0..63
    const uint c4 = tid & 3u;
    const uint c_off = c4 << 3;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint4 sA[3][BM * 4u];
    __shared__ uint4 sB[3][BN * 4u];

    const uint warp_m_row = (sgitg >> 1) * 32u;
    const uint warp_n_row = (sgitg & 1u) * 32u;
    float c[2][4][4] = {{{0.f}}};

    const uint num_k = (p.K + BK - 1u) / BK;
    if (num_k == 0u) return;

    const uint gr_a0 = row0 + r_load;
    const uint gr_a1 = row0 + r_load + 64u;
    const uint gc_b = col0 + r_load;
    const bf16_t* x_row0 = X + static_cast<ulong>(min(gr_a0, p.M - 1u)) * static_cast<ulong>(p.K);
    const bf16_t* x_row1 = X + static_cast<ulong>(min(gr_a1, p.M - 1u)) * static_cast<ulong>(p.K);
    const bf16_t* w_row  = W + static_cast<ulong>(min(gc_b,  p.N - 1u)) * static_cast<ulong>(p.K);
    const uint sw_0 = usvg_dense_detail::swizzle_c4(r_load, c4);
    const uint sw_1 = usvg_dense_detail::swizzle_c4(r_load + 64u, c4);
    const bool a0_ok = (gr_a0 < p.M);
    const bool a1_ok = (gr_a1 < p.M);
    const bool b_ok  = (gc_b  < p.N);

    auto load_stage = [&](uint kt, uint st) {
        const uint k0 = kt * BK;
        const bool k_ok = (k0 + c_off < p.K);
        const uint safe_kc = k_ok ? (k0 + c_off) : 0u;
        if (x_vec) {
            tensa_cp_async_16_z(sA[st] + sw_0, x_row0 + safe_kc, a0_ok && k_ok);
            tensa_cp_async_16_z(sA[st] + sw_1, x_row1 + safe_kc, a1_ok && k_ok);
        } else {
            usvg_dense_detail::load_bf16_row_scalar_to_u4(sA[st] + sw_0, x_row0, k0 + c_off, p.K, a0_ok);
            usvg_dense_detail::load_bf16_row_scalar_to_u4(sA[st] + sw_1, x_row1, k0 + c_off, p.K, a1_ok);
        }
        if (w_vec) {
            tensa_cp_async_16_z(sB[st] + sw_0, w_row + safe_kc, b_ok && k_ok);
        } else {
            usvg_dense_detail::load_bf16_row_scalar_to_u4(sB[st] + sw_0, w_row, k0 + c_off, p.K, b_ok);
        }
    };

    load_stage(0u, 0u);
    tensa_cp_async_commit();
    if (num_k > 1u) load_stage(1u, 1u);
    tensa_cp_async_commit();
    tensa_cp_async_wait<1>();
    __syncthreads();

    uint st = 0u;
    for (uint kt = 0u; kt < num_k; ++kt) {
        uint st2 = st + 2u;
        if (st2 >= 3u) st2 -= 3u;
        if (kt + 2u < num_k) load_stage(kt + 2u, st2);
        tensa_cp_async_commit();

        usvg_dense_detail::mma_warp_k32<2>(sA[st], sB[st], warp_m_row, warp_n_row, lane, c);

        tensa_cp_async_wait<1>();
        __syncthreads();
        st = (st == 2u) ? 0u : (st + 1u);
    }

    usvg_dense_detail::store_warp_mma_bf16<2>(
        Y, bias, row0, col0, warp_m_row, warp_n_row, p.M, p.N, p.has_bias, lane, c
    );
#else
    __shared__ ushort sA[BM * 40u];
    __shared__ ushort sB[BN * 40u];
    const uint r_base = (tid / 16u) * 8u;
    const uint c_base = (tid % 16u) * 4u;
    float acc[32] = {0.f};
    for (uint k0 = 0u; k0 < p.K; k0 += BK) {
        for (uint s = 0u; s < 2u; ++s) {
            uint ra = r_load + s * 64u;
            uint gr = row0 + ra;
            for (uint i = 0u; i < 8u; ++i) {
                uint gk = k0 + c_off + i;
                sA[ra * 40u + c_off + i] = (gr < p.M && gk < p.K) ? __ldg(X + static_cast<ulong>(gr) * p.K + gk) : 0u;
            }
        }
        uint gc = col0 + r_load;
        for (uint i = 0u; i < 8u; ++i) {
            uint gk = k0 + c_off + i;
            sB[r_load * 40u + c_off + i] = (gc < p.N && gk < p.K) ? __ldg(W + static_cast<ulong>(gc) * p.K + gk) : 0u;
        }
        __syncthreads();
        for (uint kk = 0u; kk < BK; ++kk) {
            float bv[4];
            for (uint dc = 0u; dc < 4u; ++dc) bv[dc] = bf16_to_f32(sB[(c_base + dc) * 40u + kk]);
            for (uint dr = 0u; dr < 8u; ++dr) {
                float av = bf16_to_f32(sA[(r_base + dr) * 40u + kk]);
                for (uint dc = 0u; dc < 4u; ++dc) acc[dr * 4u + dc] = fmaf(av, bv[dc], acc[dr * 4u + dc]);
            }
        }
        __syncthreads();
    }
    for (uint dr = 0u; dr < 8u; ++dr) {
        uint gr = row0 + r_base + dr;
        if (gr >= p.M) continue;
        for (uint dc = 0u; dc < 4u; ++dc) {
            uint gc = col0 + c_base + dc;
            if (gc >= p.N) continue;
            float v = acc[dr * 4u + dc];
            if (p.has_bias != 0u) v += bf16_to_f32(bias[gc]);
            Y[static_cast<ulong>(gr) * p.N + gc] = f32_to_bf16(v);
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 2b. Small-M Dense BF16 GEMM (5 <= M < 64): 32x64x32, 4 warps = 128 threads.
//     Grid: (ceil(N / 64), ceil(M / 32), 1), Block: (128, 1, 1).
// ---------------------------------------------------------------------------

TENSA_KERNEL_BOUNDS(128, 4) bf16_gemm_small(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const bf16_t* W,
    const bf16_t* bias,
    bf16_t* Y,
    DenseParams p
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= p.M || col0 >= p.N) return;

    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const bool x_vec = ((p.K & 7u) == 0u) && ((reinterpret_cast<size_t>(X) & 15u) == 0u);
    const bool w_vec = ((p.K & 7u) == 0u) && ((reinterpret_cast<size_t>(W) & 15u) == 0u);
    const uint r_load = tid >> 2;
    const uint c4 = tid & 3u;
    const uint c_off = c4 << 3;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint4 sA[2][BM * 4u];
    __shared__ uint4 sB[2][BN * 4u];
    const uint warp_m_row = (sgitg >> 1) * 16u;
    const uint warp_n_row = (sgitg & 1u) * 32u;
    float c[1][4][4] = {{{0.f}}};
    const uint num_k = (p.K + BK - 1u) / BK;
    if (num_k == 0u) return;

    const uint gr_a = row0 + r_load;
    const uint gc_b0 = col0 + r_load;
    const uint gc_b1 = col0 + r_load + 32u;
    const bf16_t* x_row  = X + static_cast<ulong>(min(gr_a,  p.M - 1u)) * static_cast<ulong>(p.K);
    const bf16_t* w_row0 = W + static_cast<ulong>(min(gc_b0, p.N - 1u)) * static_cast<ulong>(p.K);
    const bf16_t* w_row1 = W + static_cast<ulong>(min(gc_b1, p.N - 1u)) * static_cast<ulong>(p.K);
    const uint sw_0 = usvg_dense_detail::swizzle_c4(r_load, c4);
    const uint sw_1 = usvg_dense_detail::swizzle_c4(r_load + 32u, c4);

    auto load_stage = [&](uint kt, uint st) {
        const uint k0 = kt * BK;
        const bool k_ok = (k0 + c_off < p.K);
        const uint safe_kc = k_ok ? (k0 + c_off) : 0u;
        if (x_vec) tensa_cp_async_16_z(sA[st] + sw_0, x_row + safe_kc, (gr_a < p.M) && k_ok);
        else usvg_dense_detail::load_bf16_row_scalar_to_u4(sA[st] + sw_0, x_row, k0 + c_off, p.K, gr_a < p.M);
        if (w_vec) {
            tensa_cp_async_16_z(sB[st] + sw_0, w_row0 + safe_kc, (gc_b0 < p.N) && k_ok);
            tensa_cp_async_16_z(sB[st] + sw_1, w_row1 + safe_kc, (gc_b1 < p.N) && k_ok);
        } else {
            usvg_dense_detail::load_bf16_row_scalar_to_u4(sB[st] + sw_0, w_row0, k0 + c_off, p.K, gc_b0 < p.N);
            usvg_dense_detail::load_bf16_row_scalar_to_u4(sB[st] + sw_1, w_row1, k0 + c_off, p.K, gc_b1 < p.N);
        }
    };

    load_stage(0u, 0u);
    tensa_cp_async_commit();
    for (uint kt = 0u; kt < num_k; ++kt) {
        if (kt + 1u < num_k) load_stage(kt + 1u, (kt + 1u) & 1u);
        tensa_cp_async_commit();
        tensa_cp_async_wait<1>();
        __syncthreads();
        usvg_dense_detail::mma_warp_k32<1>(sA[kt & 1u], sB[kt & 1u], warp_m_row, warp_n_row, lane, c);
        __syncthreads();
    }
    usvg_dense_detail::store_warp_mma_bf16<1>(
        Y, bias, row0, col0, warp_m_row, warp_n_row, p.M, p.N, p.has_bias, lane, c
    );
#else
    __shared__ ushort sA[BM * 40u];
    __shared__ ushort sB[BN * 40u];
    const uint r_base = (tid / 16u) * 4u;
    const uint c_base = (tid % 16u) * 4u;
    float acc[16] = {0.f};
    for (uint k0 = 0u; k0 < p.K; k0 += BK) {
        uint gr = row0 + r_load;
        for (uint i = 0u; i < 8u; ++i) {
            uint gk = k0 + c_off + i;
            sA[r_load * 40u + c_off + i] = (gr < p.M && gk < p.K) ? __ldg(X + static_cast<ulong>(gr) * p.K + gk) : 0u;
        }
        for (uint s = 0u; s < 2u; ++s) {
            uint rb = r_load + s * 32u;
            uint gc = col0 + rb;
            for (uint i = 0u; i < 8u; ++i) {
                uint gk = k0 + c_off + i;
                sB[rb * 40u + c_off + i] = (gc < p.N && gk < p.K) ? __ldg(W + static_cast<ulong>(gc) * p.K + gk) : 0u;
            }
        }
        __syncthreads();
        for (uint kk = 0u; kk < BK; ++kk) {
            float bv[4];
            for (uint dc = 0u; dc < 4u; ++dc) bv[dc] = bf16_to_f32(sB[(c_base + dc) * 40u + kk]);
            for (uint dr = 0u; dr < 4u; ++dr) {
                float av = bf16_to_f32(sA[(r_base + dr) * 40u + kk]);
                for (uint dc = 0u; dc < 4u; ++dc) acc[dr * 4u + dc] = fmaf(av, bv[dc], acc[dr * 4u + dc]);
            }
        }
        __syncthreads();
    }
    for (uint dr = 0u; dr < 4u; ++dr) {
        uint gr = row0 + r_base + dr;
        if (gr >= p.M) continue;
        for (uint dc = 0u; dc < 4u; ++dc) {
            uint gc = col0 + c_base + dc;
            if (gc >= p.N) continue;
            float v = acc[dr * 4u + dc];
            if (p.has_bias != 0u) v += bf16_to_f32(bias[gc]);
            Y[static_cast<ulong>(gr) * p.N + gc] = f32_to_bf16(v);
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 3. Load-time GPU Affine Quantization (group_size = 64)
// ---------------------------------------------------------------------------

TENSA_KERNEL requantize_bf16_q8(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    uchar* q_out,
    bf16_t* scales_out,
    bf16_t* biases_out,
    RequantParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint g = tgid.x;
    const uint r = tgid.y;
    const uint n_groups = p.cols / 64u;
    if (g >= n_groups || r >= p.rows) return;

    const ulong base = static_cast<ulong>(r) * static_cast<ulong>(p.cols) + static_cast<ulong>(g) * 64ull;
    const float v0 = bf16_to_f32(src[base + lane * 2u]);
    const float v1 = bf16_to_f32(src[base + lane * 2u + 1u]);
    const float mn = simd_min(fminf(v0, v1));
    const float mx = simd_max(fmaxf(v0, v1));

    const float scale = (mx - mn) / 255.0f;
    const float inv_scale = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
    const uchar q0 = static_cast<uchar>(fminf(fmaxf(rintf((v0 - mn) * inv_scale), 0.0f), 255.0f));
    const uchar q1 = static_cast<uchar>(fminf(fmaxf(rintf((v1 - mn) * inv_scale), 0.0f), 255.0f));

    q_out[base + lane * 2u] = q0;
    q_out[base + lane * 2u + 1u] = q1;
    if (lane == 0u) {
        const ulong gidx = static_cast<ulong>(r) * static_cast<ulong>(n_groups) + static_cast<ulong>(g);
        scales_out[gidx] = f32_to_bf16(scale);
        biases_out[gidx] = f32_to_bf16(mn);
    }
}

TENSA_KERNEL requantize_bf16_q4(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    uchar* q_out,
    bf16_t* scales_out,
    bf16_t* biases_out,
    RequantParams p
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint lane = thread_index_in_simdgroup();
    const uint g = tgid.x;
    const uint r = tgid.y;
    const uint n_groups = p.cols / 64u;
    if (g >= n_groups || r >= p.rows) return;

    const ulong base = static_cast<ulong>(r) * static_cast<ulong>(p.cols) + static_cast<ulong>(g) * 64ull;
    const float v0 = bf16_to_f32(src[base + lane * 2u]);
    const float v1 = bf16_to_f32(src[base + lane * 2u + 1u]);
    const float mn = simd_min(fminf(v0, v1));
    const float mx = simd_max(fmaxf(v0, v1));

    const float scale = (mx - mn) / 15.0f;
    const float inv_scale = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
    const uchar q0 = static_cast<uchar>(fminf(fmaxf(rintf((v0 - mn) * inv_scale), 0.0f), 15.0f));
    const uchar q1 = static_cast<uchar>(fminf(fmaxf(rintf((v1 - mn) * inv_scale), 0.0f), 15.0f));

    q_out[static_cast<ulong>(r) * static_cast<ulong>(p.cols / 2u) + static_cast<ulong>(g) * 32ull + lane] =
        static_cast<uchar>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
    if (lane == 0u) {
        const ulong gidx = static_cast<ulong>(r) * static_cast<ulong>(n_groups) + static_cast<ulong>(g);
        scales_out[gidx] = f32_to_bf16(scale);
        biases_out[gidx] = f32_to_bf16(mn);
    }
}

// ---------------------------------------------------------------------------
// 4. High-bandwidth Affine Quantized GEMV (Q8 & Q4, G = 64, M <= 4)
// ---------------------------------------------------------------------------

TENSA_KERNEL_BOUNDS(128, 4) qmv_affine_8b(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const uchar* W_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* Y,
    QuantParams p
) {
    constexpr uint NR = 4u;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint n0 = gid.y * NR;
    const uint m = gid.z;
    if (n0 >= p.N || m >= p.M) return;

    const uint n_groups = p.K / 64u;
    const bf16_t* xm = X + static_cast<ulong>(m) * static_cast<ulong>(p.K);
    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint g = lane >> 3; g < n_groups; g += 4u) {
        const uint sub = (lane & 7u) * 8u;
        const uint k = g * 64u + sub;
        float xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7;
        usvg_dense_detail::load_bf16x8(xm + k, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7);
        const float xsum = (xv0 + xv1 + xv2 + xv3) + (xv4 + xv5 + xv6 + xv7);

#pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            const uint row = min(n0 + r, p.N - 1u);
            const uint2 packed = __ldg(reinterpret_cast<const uint2*>(
                W_q + static_cast<ulong>(row) * static_cast<ulong>(p.K) + static_cast<ulong>(k)
            ));
            const float dot = fmaf(xv0, float(packed.x & 0xffu),
                              fmaf(xv1, float((packed.x >> 8) & 0xffu),
                              fmaf(xv2, float((packed.x >> 16) & 0xffu),
                              fmaf(xv3, float(packed.x >> 24),
                              fmaf(xv4, float(packed.y & 0xffu),
                              fmaf(xv5, float((packed.y >> 8) & 0xffu),
                              fmaf(xv6, float((packed.y >> 16) & 0xffu),
                                   xv7 * float(packed.y >> 24))))))));
            const ulong gidx = static_cast<ulong>(row) * static_cast<ulong>(n_groups) + static_cast<ulong>(g);
            acc[r] = fmaf(bf16_to_f32(__ldg(scales + gidx)), dot,
                          fmaf(bf16_to_f32(__ldg(biases + gidx)), xsum, acc[r]));
        }
    }

#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const float val = simd_sum(acc[r]);
        const uint n = n0 + r;
        if (lane == 0u && n < p.N) {
            Y[static_cast<ulong>(m) * static_cast<ulong>(p.N) + static_cast<ulong>(n)] = f32_to_bf16(val);
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 4) qmv_affine_4b(
    TENSA_GRID_PARAM,
    const bf16_t* X,
    const uchar* W_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* Y,
    QuantParams p
) {
    constexpr uint NR = 4u;
    const uint lane = thread_index_in_simdgroup();
    const uint3 gid = thread_position_in_grid();
    const uint n0 = gid.y * NR;
    const uint m = gid.z;
    if (n0 >= p.N || m >= p.M) return;

    const uint n_groups = p.K / 64u;
    const uint k_bytes = p.K / 2u;
    const bf16_t* xm = X + static_cast<ulong>(m) * static_cast<ulong>(p.K);
    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint g = lane >> 3; g < n_groups; g += 4u) {
        const uint sub = (lane & 7u) * 8u;
        const uint k = g * 64u + sub;
        float xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7;
        usvg_dense_detail::load_bf16x8(xm + k, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7);
        const float xsum = (xv0 + xv1 + xv2 + xv3) + (xv4 + xv5 + xv6 + xv7);

#pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            const uint row = min(n0 + r, p.N - 1u);
            const uint packed = __ldg(reinterpret_cast<const uint*>(
                W_q + static_cast<ulong>(row) * static_cast<ulong>(k_bytes) + static_cast<ulong>(k >> 1)
            ));
            const float dot = fmaf(xv0, float( packed        & 0xFu),
                              fmaf(xv1, float((packed >>  4) & 0xFu),
                              fmaf(xv2, float((packed >>  8) & 0xFu),
                              fmaf(xv3, float((packed >> 12) & 0xFu),
                              fmaf(xv4, float((packed >> 16) & 0xFu),
                              fmaf(xv5, float((packed >> 20) & 0xFu),
                              fmaf(xv6, float((packed >> 24) & 0xFu),
                                   xv7 * float((packed >> 28) & 0xFu))))))));
            const ulong gidx = static_cast<ulong>(row) * static_cast<ulong>(n_groups) + static_cast<ulong>(g);
            acc[r] = fmaf(bf16_to_f32(__ldg(scales + gidx)), dot,
                          fmaf(bf16_to_f32(__ldg(biases + gidx)), xsum, acc[r]));
        }
    }

#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        const float val = simd_sum(acc[r]);
        const uint n = n0 + r;
        if (lane == 0u && n < p.N) {
            Y[static_cast<ulong>(m) * static_cast<ulong>(p.N) + static_cast<ulong>(n)] = f32_to_bf16(val);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Affine Quantized Tensor Core GEMM (Q8 & Q4, G = 64, M >= 5)
//    - qmm_affine_{8b,4b}: 128x64x32, 3-stage cp.async, single sync, ldmatrix.x4
//    - qmm_affine_{8b,4b}_small: 32x64x32 (5 <= M < 64)
// ---------------------------------------------------------------------------

template <int BITS>
__device__ __forceinline__ void usvg_qmm_large_impl(
    const bf16_t* X,
    const uchar* W_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* Y,
    QuantParams p,
    uint3 tgid
) {
    constexpr uint BM = 128u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;

    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= p.M || col0 >= p.N) return;

    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint n_groups = p.K >> 6;
    const uint packed_cols = (BITS == 4) ? (p.K >> 1) : p.K;
    const bool x_vec = ((p.K & 7u) == 0u) && ((reinterpret_cast<size_t>(X) & 15u) == 0u);
    const uint r_load = tid >> 2;
    const uint c4 = tid & 3u;
    const uint c_off = c4 << 3;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint4 sA[3][BM * 4u];
    __shared__ uint4 sB[3][BN * 4u];

    const uint warp_m_row = (sgitg >> 1) * 32u;
    const uint warp_n_row = (sgitg & 1u) * 32u;
    float c[2][4][4] = {{{0.f}}};
    const uint num_k = (p.K + BK - 1u) / BK;
    if (num_k == 0u) return;

    const uint gr_a0 = row0 + r_load;
    const uint gr_a1 = row0 + r_load + 64u;
    const uint gc_b = col0 + r_load;
    const bf16_t* x_row0 = X + static_cast<ulong>(min(gr_a0, p.M - 1u)) * static_cast<ulong>(p.K);
    const bf16_t* x_row1 = X + static_cast<ulong>(min(gr_a1, p.M - 1u)) * static_cast<ulong>(p.K);
    const uchar*  w_row  = (gc_b < p.N) ? (W_q    + static_cast<ulong>(gc_b) * static_cast<ulong>(packed_cols)) : nullptr;
    const bf16_t* s_row  = (gc_b < p.N) ? (scales + static_cast<ulong>(gc_b) * static_cast<ulong>(n_groups)) : nullptr;
    const bf16_t* b_row  = (gc_b < p.N) ? (biases + static_cast<ulong>(gc_b) * static_cast<ulong>(n_groups)) : nullptr;
    const uint sw_0 = usvg_dense_detail::swizzle_c4(r_load, c4);
    const uint sw_1 = usvg_dense_detail::swizzle_c4(r_load + 64u, c4);
    const bool a0_ok = (gr_a0 < p.M);
    const bool a1_ok = (gr_a1 < p.M);

    auto load_stage = [&](uint kt, uint st) {
        const uint k0 = kt * BK;
        const bool k_ok = (k0 + c_off < p.K);
        const uint safe_kc = k_ok ? (k0 + c_off) : 0u;
        if (x_vec) {
            tensa_cp_async_16_z(sA[st] + sw_0, x_row0 + safe_kc, a0_ok && k_ok);
            tensa_cp_async_16_z(sA[st] + sw_1, x_row1 + safe_kc, a1_ok && k_ok);
        } else {
            usvg_dense_detail::load_bf16_row_scalar_to_u4(sA[st] + sw_0, x_row0, k0 + c_off, p.K, a0_ok);
            usvg_dense_detail::load_bf16_row_scalar_to_u4(sA[st] + sw_1, x_row1, k0 + c_off, p.K, a1_ok);
        }
        if (gc_b < p.N) {
            sB[st][sw_0] = usvg_dense_detail::dequant_8_g64_to_u4<BITS>(w_row, s_row, b_row, k0 + c_off, p.K);
        } else {
            sB[st][sw_0] = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    load_stage(0u, 0u);
    tensa_cp_async_commit();
    if (num_k > 1u) load_stage(1u, 1u);
    tensa_cp_async_commit();
    tensa_cp_async_wait<1>();
    __syncthreads();

    uint st = 0u;
    for (uint kt = 0u; kt < num_k; ++kt) {
        uint st2 = st + 2u;
        if (st2 >= 3u) st2 -= 3u;
        if (kt + 2u < num_k) load_stage(kt + 2u, st2);
        tensa_cp_async_commit();

        usvg_dense_detail::mma_warp_k32<2>(sA[st], sB[st], warp_m_row, warp_n_row, lane, c);

        tensa_cp_async_wait<1>();
        __syncthreads();
        st = (st == 2u) ? 0u : (st + 1u);
    }

    usvg_dense_detail::store_warp_mma_bf16<2>(
        Y, nullptr, row0, col0, warp_m_row, warp_n_row, p.M, p.N, 0u, lane, c
    );
#else
    __shared__ ushort sA[BM * 40u];
    __shared__ ushort sB[BN * 40u];
    const uint r_base = (tid / 16u) * 8u;
    const uint c_base = (tid % 16u) * 4u;
    float acc[32] = {0.f};
    const uint gc = col0 + r_load;
    for (uint k0 = 0u; k0 < p.K; k0 += BK) {
        for (uint s = 0u; s < 2u; ++s) {
            uint ra = r_load + s * 64u;
            uint gr = row0 + ra;
            for (uint i = 0u; i < 8u; ++i) {
                uint gk = k0 + c_off + i;
                sA[ra * 40u + c_off + i] = (gr < p.M && gk < p.K) ? __ldg(X + static_cast<ulong>(gr) * p.K + gk) : 0u;
            }
        }
        uint4 dq = (gc < p.N)
            ? usvg_dense_detail::dequant_8_g64_to_u4<BITS>(
                W_q + static_cast<ulong>(gc) * packed_cols,
                scales + static_cast<ulong>(gc) * n_groups,
                biases + static_cast<ulong>(gc) * n_groups,
                k0 + c_off, p.K)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(sB + r_load * 40u + c_off) = dq;
        __syncthreads();
        for (uint kk = 0u; kk < BK; ++kk) {
            float bv[4];
            for (uint dc = 0u; dc < 4u; ++dc) bv[dc] = bf16_to_f32(sB[(c_base + dc) * 40u + kk]);
            for (uint dr = 0u; dr < 8u; ++dr) {
                float av = bf16_to_f32(sA[(r_base + dr) * 40u + kk]);
                for (uint dc = 0u; dc < 4u; ++dc) acc[dr * 4u + dc] = fmaf(av, bv[dc], acc[dr * 4u + dc]);
            }
        }
        __syncthreads();
    }
    for (uint dr = 0u; dr < 8u; ++dr) {
        uint gr = row0 + r_base + dr;
        if (gr >= p.M) continue;
        for (uint dc = 0u; dc < 4u; ++dc) {
            uint gc2 = col0 + c_base + dc;
            if (gc2 >= p.N) continue;
            Y[static_cast<ulong>(gr) * p.N + gc2] = f32_to_bf16(acc[dr * 4u + dc]);
        }
    }
#endif
}

template <int BITS>
__device__ __forceinline__ void usvg_qmm_small_impl(
    const bf16_t* X,
    const uchar* W_q,
    const bf16_t* scales,
    const bf16_t* biases,
    bf16_t* Y,
    QuantParams p,
    uint3 tgid
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;

    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= p.M || col0 >= p.N) return;

    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint n_groups = p.K >> 6;
    const uint packed_cols = (BITS == 4) ? (p.K >> 1) : p.K;
    const bool x_vec = ((p.K & 7u) == 0u) && ((reinterpret_cast<size_t>(X) & 15u) == 0u);
    const uint r_load = tid >> 2;
    const uint c4 = tid & 3u;
    const uint c_off = c4 << 3;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint4 sA[BM * 4u];
    __shared__ uint4 sB[BN * 4u];

    const uint warp_m_row = (sgitg >> 1) * 16u;
    const uint warp_n_row = (sgitg & 1u) * 32u;
    float c[1][4][4] = {{{0.f}}};
    const uint gr_a = row0 + r_load;
    const uint gc_b0 = col0 + r_load;
    const uint gc_b1 = col0 + r_load + 32u;
    const uint sw_0 = usvg_dense_detail::swizzle_c4(r_load, c4);
    const uint sw_1 = usvg_dense_detail::swizzle_c4(r_load + 32u, c4);

    for (uint k0 = 0u; k0 < p.K; k0 += BK) {
        const bool k_ok = (k0 + c_off < p.K);
        if (gr_a < p.M && x_vec && k_ok) {
            sA[sw_0] = __ldg(reinterpret_cast<const uint4*>(X + static_cast<ulong>(gr_a) * p.K + (k0 + c_off)));
        } else {
            usvg_dense_detail::load_bf16_row_scalar_to_u4(
                sA + sw_0, X + static_cast<ulong>(min(gr_a, p.M - 1u)) * p.K, k0 + c_off, p.K, gr_a < p.M
            );
        }
        sB[sw_0] = (gc_b0 < p.N)
            ? usvg_dense_detail::dequant_8_g64_to_u4<BITS>(
                W_q + static_cast<ulong>(gc_b0) * packed_cols,
                scales + static_cast<ulong>(gc_b0) * n_groups,
                biases + static_cast<ulong>(gc_b0) * n_groups,
                k0 + c_off, p.K)
            : make_uint4(0u, 0u, 0u, 0u);
        sB[sw_1] = (gc_b1 < p.N)
            ? usvg_dense_detail::dequant_8_g64_to_u4<BITS>(
                W_q + static_cast<ulong>(gc_b1) * packed_cols,
                scales + static_cast<ulong>(gc_b1) * n_groups,
                biases + static_cast<ulong>(gc_b1) * n_groups,
                k0 + c_off, p.K)
            : make_uint4(0u, 0u, 0u, 0u);
        __syncthreads();
        usvg_dense_detail::mma_warp_k32<1>(sA, sB, warp_m_row, warp_n_row, lane, c);
        __syncthreads();
    }
    usvg_dense_detail::store_warp_mma_bf16<1>(
        Y, nullptr, row0, col0, warp_m_row, warp_n_row, p.M, p.N, 0u, lane, c
    );
#else
    usvg_qmm_large_impl<BITS>(X, W_q, scales, biases, Y, p, tgid);
#endif
}

TENSA_KERNEL_BOUNDS(256, 2) qmm_affine_8b(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uchar* W_q, const bf16_t* scales, const bf16_t* biases,
    bf16_t* Y, QuantParams p
) {
    usvg_qmm_large_impl<8>(X, W_q, scales, biases, Y, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(256, 2) qmm_affine_4b(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uchar* W_q, const bf16_t* scales, const bf16_t* biases,
    bf16_t* Y, QuantParams p
) {
    usvg_qmm_large_impl<4>(X, W_q, scales, biases, Y, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 4) qmm_affine_8b_small(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uchar* W_q, const bf16_t* scales, const bf16_t* biases,
    bf16_t* Y, QuantParams p
) {
    usvg_qmm_small_impl<8>(X, W_q, scales, biases, Y, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 4) qmm_affine_4b_small(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uchar* W_q, const bf16_t* scales, const bf16_t* biases,
    bf16_t* Y, QuantParams p
) {
    usvg_qmm_small_impl<4>(X, W_q, scales, biases, Y, p, threadgroup_position_in_grid());
}
