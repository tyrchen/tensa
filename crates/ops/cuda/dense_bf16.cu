#include "common.cuh"

// ============================================================================
// Shared BF16 Dense, MLX Affine Q4/Q5/Q6/Q8, Embedding, Norm & Activation Kernels
//
// Ampere+ (SM80+) High-Throughput Implementation:
// - bf16_gemm_nax: 128x64x32, 3-stage cp.async pipeline, XOR-swizzled SMEM,
//                  ldmatrix.x4 + mma.sync.m16n8k16 (8 warps, 32x32/warp)
// - bf16_gemm:     32x64x32, 2-stage cp.async pipeline, ldmatrix.x4 (small M)
// - qmm_nax_{8b,4b}: 128x64x32 vectorized dequant + ldmatrix.x4 Tensor Core
// - qmm_affine_{4b,5b,6b,8b}: 32x64x32 tile dequant + ldmatrix.x4 (small M)
// - qmv_affine_{8b,4b}: parallel-across-groups uint4/uint2 loads (100% active lanes)
// - rmsnorm_bf16: 128-bit uint4 vectorized loads/stores + hardware cvt.rn.bf16x2
// ============================================================================

namespace tensa_bf16_detail {

// XOR bank-conflict-free swizzle for row-major [R, 32] BF16 stored as [R, 4] uint4.
__device__ __forceinline__ uint swizzle_c4(uint r, uint c4) {
    return (r << 2) | (c4 ^ ((r >> 1) & 3u));
}

// XOR bank-conflict-free swizzle for row-major [R, 64] 4-bit weights stored as [R, 2] uint4
// (32 bytes/row = 8 SMEM banks/row; XORing kh with (r>>2)&1 spreads 8 consecutive rows across
// all 32 SMEM banks with zero padding and 16-byte alignment for cp.async.16).
__device__ __forceinline__ uint swizzle_wq_c2(uint r, uint kh) {
    return (r << 1) | (kh ^ ((r >> 2) & 1u));
}

struct Q4DequantScale {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint sc2;
    uint zr2;
#else
    float sc;
    float zr_adj;
#endif
};

__device__ __forceinline__ Q4DequantScale make_q4_dequant_scale(ushort sc_bits, ushort zr_bits) {
    Q4DequantScale out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    out.sc2 = static_cast<uint>(sc_bits) | (static_cast<uint>(sc_bits) << 16);
    out.zr2 = static_cast<uint>(zr_bits) | (static_cast<uint>(zr_bits) << 16);
#else
    out.sc = bf16_to_f32(sc_bits);
    out.zr_adj = fmaf(-16.0f, out.sc, bf16_to_f32(zr_bits));
#endif
    return out;
}

// Marlin-style in-register Q4 byte -> packed BF16x2 dequantization directly feeding
// `mma.sync.m16n8k16.bf16`:
//   - SM90+/SM120a: native 2-wide `sub.rn.bf16x2` + `fma.rn.bf16x2` via exact `0x4300` (128.0 + q).
//   - SM80/SM89: zero-I2F magic-float `0x41800000` (16.0 + q) + `cvt.rn.bf16x2.f32`.
__device__ __forceinline__ uint dequant_q4_byte_to_bf16x2(uint b_byte, Q4DequantScale s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uint v = 0x43004300u | (b_byte & 0x0Fu) | ((b_byte & 0xF0u) << 12);
    uint q2, out2;
    asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(q2) : "r"(v), "r"(0x43004300u));
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(out2) : "r"(q2), "r"(s.sc2), "r"(s.zr2));
    return out2;
#else
    const float f0 = fmaf(__uint_as_float(0x41800000u | ((b_byte & 0x0Fu) << 19)), s.sc, s.zr_adj);
    const float f1 = fmaf(__uint_as_float(0x41800000u | ((b_byte & 0xF0u) << 15)), s.sc, s.zr_adj);
    return tensa_f32x2_to_bf16x2(f0, f1);
#endif
}

__device__ __forceinline__ void load_q4_16b_scalar_to_u4(
    uint4* dst_swizzled,
    const uchar* w_row,
    uint byte_start,
    uint packed_cols,
    bool row_valid
) {
    uchar tmp[16];
    if (row_valid) {
#pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            const uint off = byte_start + i;
            tmp[i] = (off < packed_cols) ? __ldg(w_row + off) : 0u;
        }
    } else {
#pragma unroll
        for (uint i = 0u; i < 16u; ++i) tmp[i] = 0u;
    }
    *dst_swizzled = *reinterpret_cast<const uint4*>(tmp);
}

__device__ __forceinline__ uint pack_f32x2_bf16(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return tensa_f32x2_to_bf16x2(lo, hi);
#else
    return static_cast<uint>(f32_to_bf16(lo)) | (static_cast<uint>(f32_to_bf16(hi)) << 16);
#endif
}

__device__ __forceinline__ void load_bf16_row_scalar_to_u4(
    uint4* dst_swizzled,
    const bf16_t* row_ptr,
    uint k_start,
    uint k_dim,
    bool row_valid
) {
    ushort tmp[8];
    if (row_valid) {
#pragma unroll
        for (uint i = 0; i < 8; ++i) {
            uint gk = k_start + i;
            tmp[i] = (gk < k_dim) ? __ldg(row_ptr + gk) : 0u;
        }
    } else {
#pragma unroll
        for (uint i = 0; i < 8; ++i) tmp[i] = 0u;
    }
    *dst_swizzled = *reinterpret_cast<const uint4*>(tmp);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// Warp MMA core with register-fragment double buffering across k_sub={0,1}:
// overlaps ldmatrix.x4 loads of k_sub=1 with mma.sync.m16n8k16 execution of k_sub=0.
template <int M_TILES>
__device__ __forceinline__ void mma_warp_k32(
    const uint4* sA,
    const uint4* sB,
    uint warp_m_row,
    uint warp_n_row,
    uint lane,
    float (&c)[M_TILES][4][4]
) {
    const uint mat = lane >> 3;          // 0..3
    const uint lane8 = lane & 7u;        // 0..7
    const uint a_row_off = lane8 + ((mat & 1u) << 3);   // 0..7 for mat 0,2; 8..15 for mat 1,3
    const uint a_c4_off  = mat >> 1;                    // 0 for mat 0,1; 1 for mat 2,3
    const uint b_row_off = lane8 + ((mat >> 1) << 3);   // 0..7 for mat 0,1; 8..15 for mat 2,3
    const uint b_c4_off  = mat & 1u;                    // 0 for mat 0,2; 1 for mat 1,3

    uint a_cur[M_TILES][4];
    uint b0_cur[4], b1_cur[4];
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        tensa_ldmatrix_x4(a_cur[mi], sA + swizzle_c4(warp_m_row + static_cast<uint>(mi) * 16u + a_row_off, a_c4_off));
    }
    tensa_ldmatrix_x4(b0_cur, sB + swizzle_c4(warp_n_row + 0u  + b_row_off, b_c4_off));
    tensa_ldmatrix_x4(b1_cur, sB + swizzle_c4(warp_n_row + 16u + b_row_off, b_c4_off));

    // Prefetch k_sub = 1 fragments into registers while issuing k_sub = 0 MMAs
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
    const float (&c)[M_TILES][4][4],
    uint out_stride = 0u
) {
    const uint gid = lane >> 2;         // 0..7
    const uint tid4 = lane & 3u;        // 0..3
    const uint ld = (out_stride != 0u) ? out_stride : n_dim;
    const bool aligned_pairs = ((ld & 1u) == 0u) && ((reinterpret_cast<size_t>(y) & 3u) == 0u);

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
                    bf16_t* dst = y + static_cast<ulong>(r0) * static_cast<ulong>(ld) + cc;
                    if (aligned_pairs) {
                        *reinterpret_cast<uint*>(dst) = packed;
                    } else {
                        dst[0] = static_cast<ushort>(packed & 0xffffu);
                        dst[1] = static_cast<ushort>(packed >> 16);
                    }
                }
                if (r1 < m_dim) {
                    const uint packed = tensa_f32x2_to_bf16x2(c[mi][ni][2] + b0, c[mi][ni][3] + b1);
                    bf16_t* dst = y + static_cast<ulong>(r1) * static_cast<ulong>(ld) + cc;
                    if (aligned_pairs) {
                        *reinterpret_cast<uint*>(dst) = packed;
                    } else {
                        dst[0] = static_cast<ushort>(packed & 0xffffu);
                        dst[1] = static_cast<ushort>(packed >> 16);
                    }
                }
            } else if (cc < n_dim) {
                float b0 = (has_bias != 0u) ? bf16_to_f32(__ldg(bias + cc)) : 0.0f;
                if (r0 < m_dim) {
                    y[static_cast<ulong>(r0) * static_cast<ulong>(ld) + cc] = f32_to_bf16(c[mi][ni][0] + b0);
                }
                if (r1 < m_dim) {
                    y[static_cast<ulong>(r1) * static_cast<ulong>(ld) + cc] = f32_to_bf16(c[mi][ni][2] + b0);
                }
            }
        }
    }
}

#endif  // __CUDA_ARCH__ >= 800

// Little-endian MLX codes can cross a byte or a U32 boundary.
__device__ __forceinline__ uint affine_code(const uchar* w, ulong index, uint bits) {
    const ulong bit = index * bits;
    const uint shift = static_cast<uint>(bit & 7u);
    uint word = static_cast<uint>(__ldg(w + (bit >> 3)));
    if (shift + bits > 8u) word |= static_cast<uint>(__ldg(w + (bit >> 3) + 1u)) << 8;
    return (word >> shift) & ((1u << bits) - 1u);
}

// Four aligned codes occupy at most three bytes (Q5 starts at bit 0 or 4; Q6 at bit 0).
template <int BITS>
__device__ __forceinline__ float4 unpack4_affine(const uchar* w, ulong index) {
    const ulong bit = index * static_cast<ulong>(BITS);
    const uchar* p = w + (bit >> 3);
    const uint word = (static_cast<uint>(__ldg(p))
        | (static_cast<uint>(__ldg(p + 1u)) << 8)
        | (static_cast<uint>(__ldg(p + 2u)) << 16)) >> static_cast<uint>(bit & 7u);
    constexpr uint mask = (1u << BITS) - 1u;
    return make_float4(
        static_cast<float>(word & mask),
        static_cast<float>((word >> BITS) & mask),
        static_cast<float>((word >> (2 * BITS)) & mask),
        static_cast<float>((word >> (3 * BITS)) & mask)
    );
}

// Vectorized 8-element affine dequantization into a packed uint4 (8 BF16s).
template <int BITS>
__device__ __forceinline__ uint4 dequant_8_to_bf16_u4(
    const uchar* w_row,
    const bf16_t* s_row,
    const bf16_t* z_row,
    uint gk,
    uint k_dim,
    uint group_size,
    uint gs_shift,
    bool fast_group
) {
    if constexpr (BITS == 4 || BITS == 8) {
        if (fast_group && (gk + 8u <= k_dim)) {
            const uint g = gk >> gs_shift;
            const float sc = bf16_to_f32(__ldg(s_row + g));
            const float zr = bf16_to_f32(__ldg(z_row + g));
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
                const float zr_adj = fmaf(-16.0f, sc, zr);
                return make_uint4(
                    pack_f32x2_bf16(
                        fmaf(__uint_as_float(0x41800000u | ((p << 19) & 0x00780000u)), sc, zr_adj),
                        fmaf(__uint_as_float(0x41800000u | ((p << 15) & 0x00780000u)), sc, zr_adj)
                    ),
                    pack_f32x2_bf16(
                        fmaf(__uint_as_float(0x41800000u | ((p << 11) & 0x00780000u)), sc, zr_adj),
                        fmaf(__uint_as_float(0x41800000u | ((p <<  7) & 0x00780000u)), sc, zr_adj)
                    ),
                    pack_f32x2_bf16(
                        fmaf(__uint_as_float(0x41800000u | ((p <<  3) & 0x00780000u)), sc, zr_adj),
                        fmaf(__uint_as_float(0x41800000u | ((p >>  1) & 0x00780000u)), sc, zr_adj)
                    ),
                    pack_f32x2_bf16(
                        fmaf(__uint_as_float(0x41800000u | ((p >>  5) & 0x00780000u)), sc, zr_adj),
                        fmaf(__uint_as_float(0x41800000u | ((p >>  9) & 0x00780000u)), sc, zr_adj)
                    )
                );
            }
        }
    } else if constexpr (BITS == 5 || BITS == 6) {
        if (fast_group && (gk + 8u <= k_dim)) {
            const uint g = gk >> gs_shift;
            const float sc = bf16_to_f32(__ldg(s_row + g));
            const float zr = bf16_to_f32(__ldg(z_row + g));
            const float4 qa = unpack4_affine<BITS>(w_row, gk);
            const float4 qb = unpack4_affine<BITS>(w_row, gk + 4u);
            return make_uint4(
                pack_f32x2_bf16(fmaf(qa.x, sc, zr), fmaf(qa.y, sc, zr)),
                pack_f32x2_bf16(fmaf(qa.z, sc, zr), fmaf(qa.w, sc, zr)),
                pack_f32x2_bf16(fmaf(qb.x, sc, zr), fmaf(qb.y, sc, zr)),
                pack_f32x2_bf16(fmaf(qb.z, sc, zr), fmaf(qb.w, sc, zr))
            );
        }
    }

    ushort out[8];
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        uint idx = gk + i;
        if (idx < k_dim) {
            uint g = idx / group_size;
            float sc = bf16_to_f32(__ldg(s_row + g));
            float zr = bf16_to_f32(__ldg(z_row + g));
            if constexpr (BITS == 8) {
                out[i] = f32_to_bf16(fmaf(float(__ldg(w_row + idx)), sc, zr));
            } else if constexpr (BITS == 5 || BITS == 6) {
                out[i] = f32_to_bf16(fmaf(float(affine_code(w_row, idx, BITS)), sc, zr));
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

// Zero-I2F IEEE-754 magic-float Q4 dot product: decodes each 4-bit unsigned nibble q in 0..15
// into exact `16.0f + q` via `0x41800000 | ((pk << s) & 0x00780000)` (pure LOP3/SHL, zero I2F
// pipe stalls!). Caller compensates by folding `-16.0f * scale` into the affine zero-point term.
__device__ __forceinline__ float q4_dot8_bias16(uint pk, uint4 xv) {
    const float x0 = bf16_to_f32(xv.x & 0xffffu), x1 = bf16_to_f32(xv.x >> 16);
    const float x2 = bf16_to_f32(xv.y & 0xffffu), x3 = bf16_to_f32(xv.y >> 16);
    const float x4 = bf16_to_f32(xv.z & 0xffffu), x5 = bf16_to_f32(xv.z >> 16);
    const float x6 = bf16_to_f32(xv.w & 0xffffu), x7 = bf16_to_f32(xv.w >> 16);
    const float q0 = __uint_as_float(0x41800000u | ((pk << 19) & 0x00780000u));
    const float q1 = __uint_as_float(0x41800000u | ((pk << 15) & 0x00780000u));
    const float q2 = __uint_as_float(0x41800000u | ((pk << 11) & 0x00780000u));
    const float q3 = __uint_as_float(0x41800000u | ((pk <<  7) & 0x00780000u));
    const float q4 = __uint_as_float(0x41800000u | ((pk <<  3) & 0x00780000u));
    const float q5 = __uint_as_float(0x41800000u | ((pk >>  1) & 0x00780000u));
    const float q6 = __uint_as_float(0x41800000u | ((pk >>  5) & 0x00780000u));
    const float q7 = __uint_as_float(0x41800000u | ((pk >>  9) & 0x00780000u));
    return fmaf(x0, q0, fmaf(x1, q1, fmaf(x2, q2, fmaf(x3, q3,
           fmaf(x4, q4, fmaf(x5, q5, fmaf(x6, q6, x7 * q7)))))));
}

__device__ __forceinline__ float bf16_sum_u4(uint4 xv) {
    return ((bf16_to_f32(xv.x & 0xffffu) + bf16_to_f32(xv.x >> 16))
          + (bf16_to_f32(xv.y & 0xffffu) + bf16_to_f32(xv.y >> 16)))
         + ((bf16_to_f32(xv.z & 0xffffu) + bf16_to_f32(xv.z >> 16))
          + (bf16_to_f32(xv.w & 0xffffu) + bf16_to_f32(xv.w >> 16)));
}

}  // namespace tensa_bf16_detail

// ---------------------------------------------------------------------------
// 1. Dense BF16 GEMV (M == 1): 4 warps/block = 4 rows/block, 128-bit loads.
//    Grid: (ceil(N / 4), 1, 1), Block: (128, 1, 1).
// ---------------------------------------------------------------------------

TENSA_KERNEL_BOUNDS(128, 4) bf16_gemv(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* w,
    const bf16_t* bias,
    bf16_t* y,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint tiisg = thread_index_in_simdgroup();
    const uint row = tgid * 4u + sgitg;
    if (row >= n_dim) return;

    const bf16_t* w_row = w + static_cast<ulong>(row) * static_cast<ulong>(k_dim);
    float acc = 0.0f;

    const bool vec8 = ((k_dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w_row) & 15u) == 0u);
    if (vec8) {
        const uint k8 = k_dim >> 3;
        const uint4* xv4 = reinterpret_cast<const uint4*>(x);
        const uint4* wv4 = reinterpret_cast<const uint4*>(w_row);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint i = tiisg; i < k8; i += 32u) {
            const uint4 xr = __ldg(xv4 + i);
            const uint4 wr = __ldg(wv4 + i);
            a0 = fmaf(bf16_to_f32(xr.x & 0xffffu), bf16_to_f32(wr.x & 0xffffu), a0);
            a1 = fmaf(bf16_to_f32(xr.x >> 16),     bf16_to_f32(wr.x >> 16),     a1);
            a2 = fmaf(bf16_to_f32(xr.y & 0xffffu), bf16_to_f32(wr.y & 0xffffu), a2);
            a3 = fmaf(bf16_to_f32(xr.y >> 16),     bf16_to_f32(wr.y >> 16),     a3);
            a0 = fmaf(bf16_to_f32(xr.z & 0xffffu), bf16_to_f32(wr.z & 0xffffu), a0);
            a1 = fmaf(bf16_to_f32(xr.z >> 16),     bf16_to_f32(wr.z >> 16),     a1);
            a2 = fmaf(bf16_to_f32(xr.w & 0xffffu), bf16_to_f32(wr.w & 0xffffu), a2);
            a3 = fmaf(bf16_to_f32(xr.w >> 16),     bf16_to_f32(wr.w >> 16),     a3);
        }
        acc = (a0 + a1) + (a2 + a3);
    } else {
        for (uint i = tiisg; i < k_dim; i += 32u) {
            acc = fmaf(bf16_to_f32(__ldg(x + i)), bf16_to_f32(__ldg(w_row + i)), acc);
        }
    }

    acc = simd_sum(acc);
    if (tiisg == 0u) {
        if (has_bias != 0u) acc += bf16_to_f32(bias[row]);
        y[row] = f32_to_bf16(acc);
    }
}

// 2-rows/warp (8 rows/block) Dense BF16 GEMV (M == 1): loads x ONCE per 2 output rows
// with 4-way independent FMA accumulators to saturate Blackwell GDDR7 bandwidth.
// Grid: (ceil(N / 8), 1, 1), Block: (128, 1, 1).
TENSA_KERNEL_BOUNDS(128, 4) bf16_gemv_nr2(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* w,
    const bf16_t* bias,
    bf16_t* y,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint tiisg = thread_index_in_simdgroup();
    const uint row0 = (tgid * 4u + sgitg) * 2u;
    if (row0 >= n_dim) return;
    const bool has_r1 = (row0 + 1u) < n_dim;
    const uint row1 = has_r1 ? (row0 + 1u) : row0;

    const bf16_t* w0_row = w + static_cast<ulong>(row0) * static_cast<ulong>(k_dim);
    const bf16_t* w1_row = w + static_cast<ulong>(row1) * static_cast<ulong>(k_dim);
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    const bool vec8 = ((k_dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w0_row) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w1_row) & 15u) == 0u);
    if (vec8) {
        const uint k8 = k_dim >> 3;
        const uint4* xv4 = reinterpret_cast<const uint4*>(x);
        const uint4* w0v4 = reinterpret_cast<const uint4*>(w0_row);
        const uint4* w1v4 = reinterpret_cast<const uint4*>(w1_row);
        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
        for (uint i = tiisg; i < k8; i += 32u) {
            const uint4 xr = __ldg(xv4 + i);
            const float x0 = bf16_to_f32(xr.x & 0xffffu), x1 = bf16_to_f32(xr.x >> 16);
            const float x2 = bf16_to_f32(xr.y & 0xffffu), x3 = bf16_to_f32(xr.y >> 16);
            const float x4 = bf16_to_f32(xr.z & 0xffffu), x5 = bf16_to_f32(xr.z >> 16);
            const float x6 = bf16_to_f32(xr.w & 0xffffu), x7 = bf16_to_f32(xr.w >> 16);

            const uint4 wr0 = __ldg(w0v4 + i);
            a00 = fmaf(x0, bf16_to_f32(wr0.x & 0xffffu), a00);
            a01 = fmaf(x1, bf16_to_f32(wr0.x >> 16),     a01);
            a02 = fmaf(x2, bf16_to_f32(wr0.y & 0xffffu), a02);
            a03 = fmaf(x3, bf16_to_f32(wr0.y >> 16),     a03);
            a00 = fmaf(x4, bf16_to_f32(wr0.z & 0xffffu), a00);
            a01 = fmaf(x5, bf16_to_f32(wr0.z >> 16),     a01);
            a02 = fmaf(x6, bf16_to_f32(wr0.w & 0xffffu), a02);
            a03 = fmaf(x7, bf16_to_f32(wr0.w >> 16),     a03);

            if (has_r1) {
                const uint4 wr1 = __ldg(w1v4 + i);
                a10 = fmaf(x0, bf16_to_f32(wr1.x & 0xffffu), a10);
                a11 = fmaf(x1, bf16_to_f32(wr1.x >> 16),     a11);
                a12 = fmaf(x2, bf16_to_f32(wr1.y & 0xffffu), a12);
                a13 = fmaf(x3, bf16_to_f32(wr1.y >> 16),     a13);
                a10 = fmaf(x4, bf16_to_f32(wr1.z & 0xffffu), a10);
                a11 = fmaf(x5, bf16_to_f32(wr1.z >> 16),     a11);
                a12 = fmaf(x6, bf16_to_f32(wr1.w & 0xffffu), a12);
                a13 = fmaf(x7, bf16_to_f32(wr1.w >> 16),     a13);
            }
        }
        acc0 = (a00 + a01) + (a02 + a03);
        acc1 = (a10 + a11) + (a12 + a13);
    } else {
        for (uint i = tiisg; i < k_dim; i += 32u) {
            const float xv = bf16_to_f32(__ldg(x + i));
            acc0 = fmaf(xv, bf16_to_f32(__ldg(w0_row + i)), acc0);
            if (has_r1) acc1 = fmaf(xv, bf16_to_f32(__ldg(w1_row + i)), acc1);
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = has_r1 ? simd_sum(acc1) : 0.0f;
    if (tiisg == 0u) {
        if (has_bias != 0u) {
            acc0 += bf16_to_f32(__ldg(bias + row0));
            if (has_r1) acc1 += bf16_to_f32(__ldg(bias + row1));
        }
        y[row0] = f32_to_bf16(acc0);
        if (has_r1) y[row1] = f32_to_bf16(acc1);
    }
}

// Register-tiled small-M BF16 GEMV (2 <= M <= 8): 2 output rows/warp = 8 rows/block,
// compile-time M-specialized (`#pragma unroll`, zero `.local` spill).
// Reads each weight row ONCE across all M input vectors (zero shared memory, zero sync).
// Grid: (ceil(N / 8), 1, 1), Block: (128, 1, 1).
template <uint M_STATIC>
__device__ __forceinline__ void bf16_gemv_smallm_t(
    const bf16_t* x,
    const bf16_t* w,
    const bf16_t* bias,
    bf16_t* y,
    uint k_dim,
    uint n_dim,
    uint has_bias,
    uint tgid
) {
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint tiisg = thread_index_in_simdgroup();
    const uint row0 = (tgid * 4u + sgitg) * 2u;
    if (row0 >= n_dim) return;

    const uint r0 = row0;
    const uint r1 = min(row0 + 1u, n_dim - 1u);
    const bf16_t* w0_row = w + static_cast<ulong>(r0) * static_cast<ulong>(k_dim);
    const bf16_t* w1_row = w + static_cast<ulong>(r1) * static_cast<ulong>(k_dim);

    float acc0[M_STATIC];
    float acc1[M_STATIC];
#pragma unroll
    for (uint m = 0u; m < M_STATIC; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    const bool vec8 = ((k_dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w0_row) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w1_row) & 15u) == 0u);
    if (vec8) {
        const uint k8 = k_dim >> 3;
        const uint4* w0v4 = reinterpret_cast<const uint4*>(w0_row);
        const uint4* w1v4 = reinterpret_cast<const uint4*>(w1_row);
        for (uint i = tiisg; i < k8; i += 32u) {
            const uint4 wr0 = __ldg(w0v4 + i);
            const uint4 wr1 = __ldg(w1v4 + i);
            const float w00 = bf16_to_f32(wr0.x & 0xffffu), w01 = bf16_to_f32(wr0.x >> 16);
            const float w02 = bf16_to_f32(wr0.y & 0xffffu), w03 = bf16_to_f32(wr0.y >> 16);
            const float w04 = bf16_to_f32(wr0.z & 0xffffu), w05 = bf16_to_f32(wr0.z >> 16);
            const float w06 = bf16_to_f32(wr0.w & 0xffffu), w07 = bf16_to_f32(wr0.w >> 16);
            const float w10 = bf16_to_f32(wr1.x & 0xffffu), w11 = bf16_to_f32(wr1.x >> 16);
            const float w12 = bf16_to_f32(wr1.y & 0xffffu), w13 = bf16_to_f32(wr1.y >> 16);
            const float w14 = bf16_to_f32(wr1.z & 0xffffu), w15 = bf16_to_f32(wr1.z >> 16);
            const float w16 = bf16_to_f32(wr1.w & 0xffffu), w17 = bf16_to_f32(wr1.w >> 16);
#pragma unroll
            for (uint m = 0u; m < M_STATIC; ++m) {
                const uint4* xv4 = reinterpret_cast<const uint4*>(x + static_cast<ulong>(m) * static_cast<ulong>(k_dim));
                const uint4 xr = __ldg(xv4 + i);
                const float x0 = bf16_to_f32(xr.x & 0xffffu), x1 = bf16_to_f32(xr.x >> 16);
                const float x2 = bf16_to_f32(xr.y & 0xffffu), x3 = bf16_to_f32(xr.y >> 16);
                const float x4 = bf16_to_f32(xr.z & 0xffffu), x5 = bf16_to_f32(xr.z >> 16);
                const float x6 = bf16_to_f32(xr.w & 0xffffu), x7 = bf16_to_f32(xr.w >> 16);
                acc0[m] = fmaf(x0, w00, fmaf(x1, w01, fmaf(x2, w02, fmaf(x3, w03,
                          fmaf(x4, w04, fmaf(x5, w05, fmaf(x6, w06, fmaf(x7, w07, acc0[m]))))))));
                acc1[m] = fmaf(x0, w10, fmaf(x1, w11, fmaf(x2, w12, fmaf(x3, w13,
                          fmaf(x4, w14, fmaf(x5, w15, fmaf(x6, w16, fmaf(x7, w17, acc1[m]))))))));
            }
        }
    } else {
        for (uint i = tiisg; i < k_dim; i += 32u) {
            const float w0v = bf16_to_f32(__ldg(w0_row + i));
            const float w1v = bf16_to_f32(__ldg(w1_row + i));
#pragma unroll
            for (uint m = 0u; m < M_STATIC; ++m) {
                const float xv = bf16_to_f32(__ldg(x + static_cast<ulong>(m) * static_cast<ulong>(k_dim) + i));
                acc0[m] = fmaf(xv, w0v, acc0[m]);
                acc1[m] = fmaf(xv, w1v, acc1[m]);
            }
        }
    }

    const float b0 = (has_bias != 0u) ? bf16_to_f32(__ldg(bias + r0)) : 0.0f;
    const float b1 = (has_bias != 0u) ? bf16_to_f32(__ldg(bias + r1)) : 0.0f;
#pragma unroll
    for (uint m = 0u; m < M_STATIC; ++m) {
        float s0 = simd_sum(acc0[m]);
        float s1 = simd_sum(acc1[m]);
        if (tiisg == 0u) {
            const ulong y_base = static_cast<ulong>(m) * static_cast<ulong>(n_dim);
            y[y_base + row0] = f32_to_bf16(s0 + b0);
            if (row0 + 1u < n_dim) y[y_base + row0 + 1u] = f32_to_bf16(s1 + b1);
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 4) bf16_gemv_smallm(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* w,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    const uint tgid = threadgroup_position_in_grid().x;
    switch (m_dim) {
        case 2u: bf16_gemv_smallm_t<2u>(x, w, bias, y, k_dim, n_dim, has_bias, tgid); break;
        case 3u: bf16_gemv_smallm_t<3u>(x, w, bias, y, k_dim, n_dim, has_bias, tgid); break;
        case 4u: bf16_gemv_smallm_t<4u>(x, w, bias, y, k_dim, n_dim, has_bias, tgid); break;
        case 5u: bf16_gemv_smallm_t<5u>(x, w, bias, y, k_dim, n_dim, has_bias, tgid); break;
        case 6u: bf16_gemv_smallm_t<6u>(x, w, bias, y, k_dim, n_dim, has_bias, tgid); break;
        case 7u: bf16_gemv_smallm_t<7u>(x, w, bias, y, k_dim, n_dim, has_bias, tgid); break;
        case 8u: bf16_gemv_smallm_t<8u>(x, w, bias, y, k_dim, n_dim, has_bias, tgid); break;
        default: break;
    }
}

// Register-tiled medium-M BF16 GEMV (9 <= M <= 16): 1 output row/warp = 4 rows/block,
// compile-time M-specialized (`#pragma unroll`, zero `.local` spill, 1x weight load across M).
// Grid: (ceil(N / 4), 1, 1), Block: (128, 1, 1).
template <uint M_STATIC>
__device__ __forceinline__ void bf16_gemv_medm_t(
    const bf16_t* x,
    const bf16_t* w,
    const bf16_t* bias,
    bf16_t* y,
    uint k_dim,
    uint n_dim,
    uint has_bias,
    uint tgid
) {
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint tiisg = thread_index_in_simdgroup();
    const uint row = tgid * 4u + sgitg;
    if (row >= n_dim) return;

    const bf16_t* w_row = w + static_cast<ulong>(row) * static_cast<ulong>(k_dim);
    float acc[M_STATIC];
#pragma unroll
    for (uint m = 0u; m < M_STATIC; ++m) acc[m] = 0.0f;

    const bool vec8 = ((k_dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w_row) & 15u) == 0u);
    if (vec8) {
        const uint k8 = k_dim >> 3;
        const uint4* wv4 = reinterpret_cast<const uint4*>(w_row);
        for (uint i = tiisg; i < k8; i += 32u) {
            const uint4 wr = __ldg(wv4 + i);
            const float w0 = bf16_to_f32(wr.x & 0xffffu), w1 = bf16_to_f32(wr.x >> 16);
            const float w2 = bf16_to_f32(wr.y & 0xffffu), w3 = bf16_to_f32(wr.y >> 16);
            const float w4 = bf16_to_f32(wr.z & 0xffffu), w5 = bf16_to_f32(wr.z >> 16);
            const float w6 = bf16_to_f32(wr.w & 0xffffu), w7 = bf16_to_f32(wr.w >> 16);
#pragma unroll
            for (uint m = 0u; m < M_STATIC; ++m) {
                const uint4* xv4 = reinterpret_cast<const uint4*>(x + static_cast<ulong>(m) * static_cast<ulong>(k_dim));
                const uint4 xr = __ldg(xv4 + i);
                const float x0 = bf16_to_f32(xr.x & 0xffffu), x1 = bf16_to_f32(xr.x >> 16);
                const float x2 = bf16_to_f32(xr.y & 0xffffu), x3 = bf16_to_f32(xr.y >> 16);
                const float x4 = bf16_to_f32(xr.z & 0xffffu), x5 = bf16_to_f32(xr.z >> 16);
                const float x6 = bf16_to_f32(xr.w & 0xffffu), x7 = bf16_to_f32(xr.w >> 16);
                acc[m] = fmaf(x0, w0, fmaf(x1, w1, fmaf(x2, w2, fmaf(x3, w3,
                         fmaf(x4, w4, fmaf(x5, w5, fmaf(x6, w6, fmaf(x7, w7, acc[m]))))))));
            }
        }
    } else {
        for (uint i = tiisg; i < k_dim; i += 32u) {
            const float wv = bf16_to_f32(__ldg(w_row + i));
#pragma unroll
            for (uint m = 0u; m < M_STATIC; ++m) {
                acc[m] = fmaf(bf16_to_f32(__ldg(x + static_cast<ulong>(m) * static_cast<ulong>(k_dim) + i)), wv, acc[m]);
            }
        }
    }

    const float bv = (has_bias != 0u) ? bf16_to_f32(__ldg(bias + row)) : 0.0f;
#pragma unroll
    for (uint m = 0u; m < M_STATIC; ++m) {
        float s = simd_sum(acc[m]);
        if (tiisg == 0u) {
            y[static_cast<ulong>(m) * static_cast<ulong>(n_dim) + row] = f32_to_bf16(s + bv);
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 2) bf16_gemv_medm(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* w,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    const uint tgid = threadgroup_position_in_grid().x;
    switch (m_dim) {
        case  9u: bf16_gemv_medm_t< 9u>(x, w, bias, y, k_dim, n_dim, has_bias, tgid); break;
        case 10u: bf16_gemv_medm_t<10u>(x, w, bias, y, k_dim, n_dim, has_bias, tgid); break;
        case 11u: bf16_gemv_medm_t<11u>(x, w, bias, y, k_dim, n_dim, has_bias, tgid); break;
        case 12u: bf16_gemv_medm_t<12u>(x, w, bias, y, k_dim, n_dim, has_bias, tgid); break;
        case 13u: bf16_gemv_medm_t<13u>(x, w, bias, y, k_dim, n_dim, has_bias, tgid); break;
        case 14u: bf16_gemv_medm_t<14u>(x, w, bias, y, k_dim, n_dim, has_bias, tgid); break;
        case 15u: bf16_gemv_medm_t<15u>(x, w, bias, y, k_dim, n_dim, has_bias, tgid); break;
        case 16u: bf16_gemv_medm_t<16u>(x, w, bias, y, k_dim, n_dim, has_bias, tgid); break;
        default: break;
    }
}

// ---------------------------------------------------------------------------
// 2a. Dense BF16 GEMM (small M < 64): 32x64x32, 4 warps = 128 threads,
//     2-stage cp.async + XOR-swizzled SMEM + ldmatrix.x4 Tensor Cores.
//     Grid: (ceil(N / 64), ceil(M / 32), 1), Block: (128, 1, 1).
// ---------------------------------------------------------------------------

TENSA_KERNEL_BOUNDS(128, 4) bf16_gemm(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* w,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const bool x_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(x) & 15u) == 0u);
    const bool w_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(w) & 15u) == 0u);
    const uint r_load = tid >> 2;        // 0..31
    const uint c4 = tid & 3u;            // 0..3
    const uint c_off = c4 << 3;          // 0, 8, 16, 24

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint4 sA[2][BM * 4u];
    __shared__ uint4 sB[2][BN * 4u];

    const uint warp_m_row = (sgitg >> 1) * 16u;
    const uint warp_n_row = (sgitg & 1u) * 32u;
    float c[1][4][4] = {{{0.f}}};

    const uint num_k = (k_dim + BK - 1u) / BK;
    const uint gr_a = row0 + r_load;
    const uint safe_gr_a = min(gr_a, m_dim - 1u);
    const uint gc_b0 = col0 + r_load;
    const uint gc_b1 = col0 + r_load + 32u;
    const uint safe_gc_b0 = min(gc_b0, n_dim - 1u);
    const uint safe_gc_b1 = min(gc_b1, n_dim - 1u);

    auto load_stage = [&](uint kt, uint st) {
        const uint k0 = kt * BK;
        const bool k_ok = (k0 + c_off < k_dim);
        const uint safe_kc = k_ok ? (k0 + c_off) : 0u;
        uint4* dst_a = sA[st] + tensa_bf16_detail::swizzle_c4(r_load, c4);
        if (x_vec) {
            tensa_cp_async_16_z(
                dst_a,
                x + static_cast<ulong>(safe_gr_a) * static_cast<ulong>(k_dim) + safe_kc,
                (gr_a < m_dim) && k_ok
            );
        } else {
            tensa_bf16_detail::load_bf16_row_scalar_to_u4(
                dst_a,
                x + static_cast<ulong>(safe_gr_a) * static_cast<ulong>(k_dim),
                k0 + c_off, k_dim, gr_a < m_dim
            );
        }
        uint4* dst_b0 = sB[st] + tensa_bf16_detail::swizzle_c4(r_load, c4);
        uint4* dst_b1 = sB[st] + tensa_bf16_detail::swizzle_c4(r_load + 32u, c4);
        if (w_vec) {
            tensa_cp_async_16_z(
                dst_b0,
                w + static_cast<ulong>(safe_gc_b0) * static_cast<ulong>(k_dim) + safe_kc,
                (gc_b0 < n_dim) && k_ok
            );
            tensa_cp_async_16_z(
                dst_b1,
                w + static_cast<ulong>(safe_gc_b1) * static_cast<ulong>(k_dim) + safe_kc,
                (gc_b1 < n_dim) && k_ok
            );
        } else {
            tensa_bf16_detail::load_bf16_row_scalar_to_u4(
                dst_b0, w + static_cast<ulong>(safe_gc_b0) * static_cast<ulong>(k_dim),
                k0 + c_off, k_dim, gc_b0 < n_dim
            );
            tensa_bf16_detail::load_bf16_row_scalar_to_u4(
                dst_b1, w + static_cast<ulong>(safe_gc_b1) * static_cast<ulong>(k_dim),
                k0 + c_off, k_dim, gc_b1 < n_dim
            );
        }
    };

    if (num_k > 0u) {
        load_stage(0u, 0u);
        tensa_cp_async_commit();
        tensa_cp_async_wait<0>();
        __syncthreads();
    }

    uint cur = 0u;
    for (uint kt = 0u; kt < num_k; ++kt) {
        const uint nxt = cur ^ 1u;
        if (kt + 1u < num_k) {
            load_stage(kt + 1u, nxt);
            tensa_cp_async_commit();
        }
        tensa_bf16_detail::mma_warp_k32<1>(sA[cur], sB[cur], warp_m_row, warp_n_row, lane, c);
        if (kt + 1u < num_k) {
            tensa_cp_async_wait<0>();
            __syncthreads();
        }
        cur = nxt;
    }

    tensa_bf16_detail::store_warp_mma_bf16<1>(
        y, bias, row0, col0, warp_m_row, warp_n_row, m_dim, n_dim, has_bias, lane, c
    );
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    // Turing SM75 native FP16 Tensor Core path (`mma.sync.m16n8k8.f32.f16.f16.f32`, 65 TFLOPS on T4):
    // converts BF16 inputs to clamped FP16 once on SMEM store, then runs back-to-back Tensor Core MMAs
    // with FP32 accumulation (zero register/conversion overhead inside the inner MMA loop).
    constexpr uint BK_PAD = 36u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint warp_m_row = (sgitg >> 1) * 16u;
    const uint warp_n_row = (sgitg & 1u) * 32u;

    __shared__ ushort sA[BM * BK_PAD];
    __shared__ ushort sB[BN * BK_PAD];
    float c[1][4][4] = {{{0.f}}};

    for (uint k0 = 0u; k0 < k_dim; k0 += BK) {
        const uint gr = row0 + r_load;
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint gk = k0 + c_off + i;
            sA[r_load * BK_PAD + c_off + i] = (gr < m_dim && gk < k_dim)
                ? tensa_bf16_to_tc_smem(__ldg(x + static_cast<ulong>(gr) * k_dim + gk))
                : 0u;
        }
#pragma unroll
        for (uint s = 0u; s < 2u; ++s) {
            const uint rb = r_load + s * 32u;
            const uint gc = col0 + rb;
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uint gk = k0 + c_off + i;
                sB[rb * BK_PAD + c_off + i] = (gc < n_dim && gk < k_dim)
                    ? tensa_bf16_to_tc_smem(__ldg(w + static_cast<ulong>(gc) * k_dim + gk))
                    : 0u;
            }
        }
        __syncthreads();

#pragma unroll
        for (uint kk = 0u; kk < BK; kk += 16u) {
            const uint c0 = kk + tid4 * 2u;
            const uint c1 = c0 + 8u;
            const ushort* ap0 = sA + (warp_m_row + gid) * BK_PAD;
            const ushort* ap1 = sA + (warp_m_row + gid + 8u) * BK_PAD;
            const uint af[4] = {
                tensa_pack_bf16x2(ap0[c0], ap0[c0 + 1u]),
                tensa_pack_bf16x2(ap1[c0], ap1[c0 + 1u]),
                tensa_pack_bf16x2(ap0[c1], ap0[c1 + 1u]),
                tensa_pack_bf16x2(ap1[c1], ap1[c1 + 1u]),
            };
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const ushort* bp = sB + (warp_n_row + static_cast<uint>(ni) * 8u + gid) * BK_PAD;
                const uint bf[2] = {
                    tensa_pack_bf16x2(bp[c0], bp[c0 + 1u]),
                    tensa_pack_bf16x2(bp[c1], bp[c1 + 1u]),
                };
                tensa_mma_m16n8k16_tc(c[0][ni], af, bf, c[0][ni]);
            }
        }
        __syncthreads();
    }

    const uint gr0 = row0 + warp_m_row + gid;
    const uint gr1 = gr0 + 8u;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint gc0 = col0 + warp_n_row + static_cast<uint>(ni) * 8u + tid4 * 2u;
        const uint gc1 = gc0 + 1u;
        const float b0 = (has_bias != 0u && gc0 < n_dim) ? bf16_to_f32(__ldg(bias + gc0)) : 0.0f;
        const float b1 = (has_bias != 0u && gc1 < n_dim) ? bf16_to_f32(__ldg(bias + gc1)) : 0.0f;
        if (gr0 < m_dim) {
            const ulong base = static_cast<ulong>(gr0) * n_dim;
            if (gc0 < n_dim) y[base + gc0] = f32_to_bf16(c[0][ni][0] + b0);
            if (gc1 < n_dim) y[base + gc1] = f32_to_bf16(c[0][ni][1] + b1);
        }
        if (gr1 < m_dim) {
            const ulong base = static_cast<ulong>(gr1) * n_dim;
            if (gc0 < n_dim) y[base + gc0] = f32_to_bf16(c[0][ni][2] + b0);
            if (gc1 < n_dim) y[base + gc1] = f32_to_bf16(c[0][ni][3] + b1);
        }
    }
#else
    __shared__ ushort sA[BM * 40u];
    __shared__ ushort sB[BN * 40u];
    const uint r_base = (tid / 16u) * 4u;
    const uint c_base = (tid % 16u) * 4u;
    float acc[16] = {0.f};

    for (uint k0 = 0u; k0 < k_dim; k0 += BK) {
        const uint gr = row0 + r_load;
        for (uint i = 0u; i < 8u; ++i) {
            uint gk = k0 + c_off + i;
            sA[r_load * 40u + c_off + i] =
                (gr < m_dim && gk < k_dim) ? __ldg(x + static_cast<ulong>(gr) * k_dim + gk) : 0u;
        }
        for (uint s = 0u; s < 2u; ++s) {
            const uint rb = r_load + s * 32u;
            const uint gc = col0 + rb;
            for (uint i = 0u; i < 8u; ++i) {
                uint gk = k0 + c_off + i;
                sB[rb * 40u + c_off + i] =
                    (gc < n_dim && gk < k_dim) ? __ldg(w + static_cast<ulong>(gc) * k_dim + gk) : 0u;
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
    const uint ld = (out_stride != 0u) ? out_stride : n_dim;
    for (uint dr = 0u; dr < 4u; ++dr) {
        uint gr = row0 + r_base + dr;
        if (gr >= m_dim) continue;
        for (uint dc = 0u; dc < 4u; ++dc) {
            uint gc = col0 + c_base + dc;
            if (gc >= n_dim) continue;
            float v = acc[dr * 4u + dc];
            if (has_bias != 0u) v += bf16_to_f32(bias[gc]);
            y[static_cast<ulong>(gr) * static_cast<ulong>(ld) + gc] = f32_to_bf16(v);
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 2a-bis. Dense BF16 Batched-Decode Tensor Core GEMM (9 <= M <= 16, K % 64 == 0):
//         Unified 16xBNx(WARPS_K*32) BF16 Tensor Core GEMM (4 warps = 128 threads,
//         WARPS_N x WARPS_K warp-split-K, 3-stage cp.async pipeline).
//         Specializations:
//           - 16x32x64  (WARPS_K=2, 2N x 2K): wide-N Attention/LM-Head (N >= 16384)
//           - 16x16x128 (WARPS_K=4, 1N x 4K): mid-N projections (N = 256..16383)
//           - 16x8x128  (WARPS_K=4, 1N x 4K): skinny-N MoE Router (N = 64..255)
// ---------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <uint BN, uint WARPS_K>
__device__ __forceinline__ void bf16_gemm_m16_tc_impl(
    const bf16_t* x,
    const bf16_t* w,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias,
    uint3 tgid
) {
    constexpr uint BM = 16u;
    constexpr uint WARPS_N = 4u / WARPS_K;
    constexpr uint BK = WARPS_K * 32u;
    constexpr uint N_ITERS = (BN / WARPS_N) / 8u;  // 1 for BN=8, 2 for BN=16/32
    constexpr uint B_ROWS = (BN < 16u) ? 16u : BN;
    constexpr uint RED_SLOTS = WARPS_K - 1u;

    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint wn = (WARPS_N > 1u) ? (warp_id & (WARPS_N - 1u)) : 0u;
    const uint wk = (WARPS_N > 1u) ? (warp_id / WARPS_N) : warp_id;

    __shared__ uint4 sA[3][WARPS_K][BM * 4u];
    __shared__ uint4 sB[3][WARPS_K][B_ROWS * 4u];
    __shared__ float sRed[RED_SLOTS][BM * BN];

    float c[N_ITERS][4] = {{0.f}};
    const uint num_k = (k_dim + BK - 1u) / BK;
    if (num_k == 0u) return;

    const bool x_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(x) & 15u) == 0u);
    const bool w_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(w) & 15u) == 0u);

    const uint r_load = tid >> 3;   // 0..15
    const uint c8 = tid & 7u;       // 0..7
    const uint kh0 = c8 >> 2;       // 0..1
    const uint c4 = c8 & 3u;        // 0..3
    const uint c_off0 = c8 << 3;
    const uint gr_a = row0 + r_load;
    const bool a_ok = (gr_a < m_dim);
    const bf16_t* x_row = x + static_cast<ulong>(a_ok ? gr_a : 0u) * static_cast<ulong>(k_dim);

    const uint gc_b0 = col0 + r_load;
    const bool b0_ok = (r_load < BN) && (gc_b0 < n_dim);
    const bf16_t* w_row0 = w + static_cast<ulong>(b0_ok ? gc_b0 : 0u) * static_cast<ulong>(k_dim);
    const uint gc_b1 = col0 + r_load + 16u;
    const bool b1_ok = (BN > 16u) && (gc_b1 < n_dim);
    const bf16_t* w_row1 = w + static_cast<ulong>(b1_ok ? gc_b1 : 0u) * static_cast<ulong>(k_dim);
    const uint sw0 = tensa_bf16_detail::swizzle_c4(r_load, c4);
    const uint sw1 = tensa_bf16_detail::swizzle_c4(r_load + 16u, c4);

    auto load_stage = [&](uint kt, uint st) {
        const uint k0 = kt * BK;
        const bool k0_ok = (k0 + c_off0 < k_dim);
        const uint safe_k0 = k0_ok ? (k0 + c_off0) : 0u;
        if (x_vec) {
            tensa_cp_async_16_z(sA[st][kh0] + sw0, x_row + safe_k0, a_ok && k0_ok);
        } else {
            tensa_bf16_detail::load_bf16_row_scalar_to_u4(sA[st][kh0] + sw0, x_row, k0 + c_off0, k_dim, a_ok);
        }
        if (r_load < BN) {
            if (w_vec) {
                tensa_cp_async_16_z(sB[st][kh0] + sw0, w_row0 + safe_k0, b0_ok && k0_ok);
            } else {
                tensa_bf16_detail::load_bf16_row_scalar_to_u4(sB[st][kh0] + sw0, w_row0, k0 + c_off0, k_dim, b0_ok);
            }
        }
        if constexpr (BN > 16u) {
            if (w_vec) {
                tensa_cp_async_16_z(sB[st][kh0] + sw1, w_row1 + safe_k0, b1_ok && k0_ok);
            } else {
                tensa_bf16_detail::load_bf16_row_scalar_to_u4(sB[st][kh0] + sw1, w_row1, k0 + c_off0, k_dim, b1_ok);
            }
        }
        if constexpr (WARPS_K == 4u) {
            const uint kh1 = kh0 + 2u;
            const uint c_off1 = (c8 + 8u) << 3;
            const bool k1_ok = (k0 + c_off1 < k_dim);
            const uint safe_k1 = k1_ok ? (k0 + c_off1) : 0u;
            if (x_vec) {
                tensa_cp_async_16_z(sA[st][kh1] + sw0, x_row + safe_k1, a_ok && k1_ok);
            } else {
                tensa_bf16_detail::load_bf16_row_scalar_to_u4(sA[st][kh1] + sw0, x_row, k0 + c_off1, k_dim, a_ok);
            }
            if (r_load < BN) {
                if (w_vec) {
                    tensa_cp_async_16_z(sB[st][kh1] + sw0, w_row0 + safe_k1, b0_ok && k1_ok);
                } else {
                    tensa_bf16_detail::load_bf16_row_scalar_to_u4(sB[st][kh1] + sw0, w_row0, k0 + c_off1, k_dim, b0_ok);
                }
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
    const uint b_row_off = lane8 + ((mat >> 1) << 3);
    const uint b_c4_off = mat & 1u;
    const uint warp_n_row = wn * (BN / WARPS_N);

    uint st = 0u;
    for (uint kt = 0u; kt < num_k; ++kt) {
        uint st2 = st + 2u;
        if (st2 >= 3u) st2 -= 3u;
        if (kt + 2u < num_k) load_stage(kt + 2u, st2);
        tensa_cp_async_commit();

        uint a0[4], a1[4], b0[4], b1[4];
        tensa_ldmatrix_x4(a0, sA[st][wk] + tensa_bf16_detail::swizzle_c4(a_row_off, a_c4_off));
        tensa_ldmatrix_x4(b0, sB[st][wk] + tensa_bf16_detail::swizzle_c4(warp_n_row + b_row_off, b_c4_off));
        tensa_ldmatrix_x4(a1, sA[st][wk] + tensa_bf16_detail::swizzle_c4(a_row_off, 2u + a_c4_off));
        tensa_ldmatrix_x4(b1, sB[st][wk] + tensa_bf16_detail::swizzle_c4(warp_n_row + b_row_off, 2u + b_c4_off));
        {
            const uint bf0[2] = {b0[0], b0[1]};
            tensa_mma_m16n8k16_bf16(c[0], a0, bf0, c[0]);
            if constexpr (N_ITERS == 2u) {
                const uint bf1[2] = {b0[2], b0[3]};
                tensa_mma_m16n8k16_bf16(c[1], a0, bf1, c[1]);
            }
        }
        {
            const uint bf0[2] = {b1[0], b1[1]};
            tensa_mma_m16n8k16_bf16(c[0], a1, bf0, c[0]);
            if constexpr (N_ITERS == 2u) {
                const uint bf1[2] = {b1[2], b1[3]};
                tensa_mma_m16n8k16_bf16(c[1], a1, bf1, c[1]);
            }
        }

        tensa_cp_async_wait<1>();
        __syncthreads();
        st = (st == 2u) ? 0u : (st + 1u);
    }

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    if (wk > 0u) {
        const uint slot = wk - 1u;
#pragma unroll
        for (uint ni = 0u; ni < N_ITERS; ++ni) {
            const uint lc = warp_n_row + ni * 8u + tid4 * 2u;
            sRed[slot][gid * BN + lc] = c[ni][0];
            sRed[slot][gid * BN + lc + 1u] = c[ni][1];
            sRed[slot][(gid + 8u) * BN + lc] = c[ni][2];
            sRed[slot][(gid + 8u) * BN + lc + 1u] = c[ni][3];
        }
    }
    __syncthreads();

    if (wk == 0u) {
        const bool aligned_pairs = ((n_dim & 1u) == 0u) && ((reinterpret_cast<size_t>(y) & 3u) == 0u);
        const uint r0 = row0 + gid;
        const uint r1 = r0 + 8u;
#pragma unroll
        for (uint ni = 0u; ni < N_ITERS; ++ni) {
            const uint lc = warp_n_row + ni * 8u + tid4 * 2u;
            const uint cc = col0 + lc;
            float v00 = c[ni][0], v01 = c[ni][1], v10 = c[ni][2], v11 = c[ni][3];
#pragma unroll
            for (uint s = 0u; s < RED_SLOTS; ++s) {
                v00 += sRed[s][gid * BN + lc];
                v01 += sRed[s][gid * BN + lc + 1u];
                v10 += sRed[s][(gid + 8u) * BN + lc];
                v11 += sRed[s][(gid + 8u) * BN + lc + 1u];
            }
            if (cc + 1u < n_dim) {
                const float bv0 = (has_bias != 0u) ? bf16_to_f32(__ldg(bias + cc)) : 0.0f;
                const float bv1 = (has_bias != 0u) ? bf16_to_f32(__ldg(bias + cc + 1u)) : 0.0f;
                if (r0 < m_dim) {
                    const uint packed = tensa_f32x2_to_bf16x2(v00 + bv0, v01 + bv1);
                    bf16_t* dst = y + static_cast<ulong>(r0) * static_cast<ulong>(n_dim) + cc;
                    if (aligned_pairs) *reinterpret_cast<uint*>(dst) = packed;
                    else { dst[0] = static_cast<ushort>(packed & 0xffffu); dst[1] = static_cast<ushort>(packed >> 16); }
                }
                if (r1 < m_dim) {
                    const uint packed = tensa_f32x2_to_bf16x2(v10 + bv0, v11 + bv1);
                    bf16_t* dst = y + static_cast<ulong>(r1) * static_cast<ulong>(n_dim) + cc;
                    if (aligned_pairs) *reinterpret_cast<uint*>(dst) = packed;
                    else { dst[0] = static_cast<ushort>(packed & 0xffffu); dst[1] = static_cast<ushort>(packed >> 16); }
                }
            } else if (cc < n_dim) {
                const float bv0 = (has_bias != 0u) ? bf16_to_f32(__ldg(bias + cc)) : 0.0f;
                if (r0 < m_dim) y[static_cast<ulong>(r0) * static_cast<ulong>(n_dim) + cc] = f32_to_bf16(v00 + bv0);
                if (r1 < m_dim) y[static_cast<ulong>(r1) * static_cast<ulong>(n_dim) + cc] = f32_to_bf16(v10 + bv0);
            }
        }
    }
}
#endif

TENSA_KERNEL_BOUNDS(128, 4) bf16_gemm_m16_tc(
    TENSA_GRID_PARAM,
    const bf16_t* x, const bf16_t* w, const bf16_t* bias, bf16_t* y,
    uint m_dim, uint k_dim, uint n_dim, uint has_bias
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    bf16_gemm_m16_tc_impl<32u, 2u>(x, w, bias, y, m_dim, k_dim, n_dim, has_bias, threadgroup_position_in_grid());
#else
    (void)x; (void)w; (void)bias; (void)y; (void)m_dim; (void)k_dim; (void)n_dim; (void)has_bias;
#endif
}

TENSA_KERNEL_BOUNDS(128, 3) bf16_gemm_m16n16_tc(
    TENSA_GRID_PARAM,
    const bf16_t* x, const bf16_t* w, const bf16_t* bias, bf16_t* y,
    uint m_dim, uint k_dim, uint n_dim, uint has_bias
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    bf16_gemm_m16_tc_impl<16u, 4u>(x, w, bias, y, m_dim, k_dim, n_dim, has_bias, threadgroup_position_in_grid());
#else
    (void)x; (void)w; (void)bias; (void)y; (void)m_dim; (void)k_dim; (void)n_dim; (void)has_bias;
#endif
}

TENSA_KERNEL_BOUNDS(128, 3) bf16_gemm_m16n8_tc(
    TENSA_GRID_PARAM,
    const bf16_t* x, const bf16_t* w, const bf16_t* bias, bf16_t* y,
    uint m_dim, uint k_dim, uint n_dim, uint has_bias
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    bf16_gemm_m16_tc_impl<8u, 4u>(x, w, bias, y, m_dim, k_dim, n_dim, has_bias, threadgroup_position_in_grid());
#else
    (void)x; (void)w; (void)bias; (void)y; (void)m_dim; (void)k_dim; (void)n_dim; (void)has_bias;
#endif
}

// ---------------------------------------------------------------------------
// 2b. Dense BF16 Tensor Core GEMM (M >= 64, N >= 64): 128x128x32, 8 warps = 256 threads,
//     3-stage cp.async pipeline (single __syncthreads()/K-tile) + CTA L2 swizzling
//     + XOR-swizzled SMEM (48 KiB) + ldmatrix.x4 (64x32/warp = 4x4 MMAs).
//     Grid: (ceil(N / 128), ceil(M / 128), 1), Block: (256, 1, 1).
// ---------------------------------------------------------------------------

TENSA_KERNEL_BOUNDS(256, 2) bf16_gemm_nax(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* w,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    constexpr uint BM = 128u;
    constexpr uint BN = 128u;
    constexpr uint BK = 32u;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint num_m = (m_dim + BM - 1u) / BM;
    const uint num_n = (n_dim + BN - 1u) / BN;
    if (tgid.y >= num_m || tgid.x >= num_n) return;

    // CTA L2 swizzling: walk 8 M-tiles vertically per N-column so neighboring SMs share B in L2.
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
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const bool x_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(x) & 15u) == 0u);
    const bool w_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(w) & 15u) == 0u);
    const uint r_load = tid >> 2;   // 0..63
    const uint c4 = tid & 3u;       // 0..3
    const uint c_off = c4 << 3;     // 0, 8, 16, 24

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint4 sA[3][BM * 4u];
    __shared__ uint4 sB[3][BN * 4u];

    // 2x4 warp layout: each warp owns 64 rows x 32 cols = 4x4 m16n8k16 MMAs
    const uint warp_m_row = (sgitg >> 2) * 64u;  // 0, 64
    const uint warp_n_row = (sgitg & 3u) * 32u;  // 0, 32, 64, 96
    float c[4][4][4] = {{{0.f}}};

    const uint num_k = (k_dim + BK - 1u) / BK;
    if (num_k == 0u) return;

    const uint gr_a0 = row0 + r_load;
    const uint gr_a1 = row0 + r_load + 64u;
    const uint safe_gr_a0 = min(gr_a0, m_dim - 1u);
    const uint safe_gr_a1 = min(gr_a1, m_dim - 1u);
    const uint gc_b0 = col0 + r_load;
    const uint gc_b1 = col0 + r_load + 64u;
    const uint safe_gc_b0 = min(gc_b0, n_dim - 1u);
    const uint safe_gc_b1 = min(gc_b1, n_dim - 1u);

    const bf16_t* x_row0 = x + static_cast<ulong>(safe_gr_a0) * static_cast<ulong>(k_dim);
    const bf16_t* x_row1 = x + static_cast<ulong>(safe_gr_a1) * static_cast<ulong>(k_dim);
    const bf16_t* w_row0 = w + static_cast<ulong>(safe_gc_b0) * static_cast<ulong>(k_dim);
    const bf16_t* w_row1 = w + static_cast<ulong>(safe_gc_b1) * static_cast<ulong>(k_dim);
    const uint sw_0 = tensa_bf16_detail::swizzle_c4(r_load, c4);
    const uint sw_1 = tensa_bf16_detail::swizzle_c4(r_load + 64u, c4);
    const bool a0_ok = (gr_a0 < m_dim);
    const bool a1_ok = (gr_a1 < m_dim);
    const bool b0_ok = (gc_b0 < n_dim);
    const bool b1_ok = (gc_b1 < n_dim);

    auto load_stage = [&](uint kt, uint st) {
        const uint k0 = kt * BK;
        const bool k_ok = (k0 + c_off < k_dim);
        const uint safe_kc = k_ok ? (k0 + c_off) : 0u;
        if (x_vec) {
            tensa_cp_async_16_z(sA[st] + sw_0, x_row0 + safe_kc, a0_ok && k_ok);
            tensa_cp_async_16_z(sA[st] + sw_1, x_row1 + safe_kc, a1_ok && k_ok);
        } else {
            tensa_bf16_detail::load_bf16_row_scalar_to_u4(sA[st] + sw_0, x_row0, k0 + c_off, k_dim, a0_ok);
            tensa_bf16_detail::load_bf16_row_scalar_to_u4(sA[st] + sw_1, x_row1, k0 + c_off, k_dim, a1_ok);
        }
        if (w_vec) {
            tensa_cp_async_16_z(sB[st] + sw_0, w_row0 + safe_kc, b0_ok && k_ok);
            tensa_cp_async_16_z(sB[st] + sw_1, w_row1 + safe_kc, b1_ok && k_ok);
        } else {
            tensa_bf16_detail::load_bf16_row_scalar_to_u4(sB[st] + sw_0, w_row0, k0 + c_off, k_dim, b0_ok);
            tensa_bf16_detail::load_bf16_row_scalar_to_u4(sB[st] + sw_1, w_row1, k0 + c_off, k_dim, b1_ok);
        }
    };

    // 3-stage pipeline with ONE __syncthreads() per K-tile:
    // Stage st is computed while stage (st+1)%3 is already in flight and stage (st+2)%3 is queued.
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

        tensa_bf16_detail::mma_warp_k32<4>(sA[st], sB[st], warp_m_row, warp_n_row, lane, c);

        tensa_cp_async_wait<1>();
        __syncthreads();
        st = (st == 2u) ? 0u : (st + 1u);
    }

    tensa_bf16_detail::store_warp_mma_bf16<4>(
        y, bias, row0, col0, warp_m_row, warp_n_row, m_dim, n_dim, has_bias, lane, c
    );
#else
    __shared__ ushort sA[BM * 40u];
    __shared__ ushort sB[BN * 40u];
    const uint r_base = (tid / 16u) * 8u;
    const uint c_base = (tid % 16u) * 8u;
    float acc[64] = {0.f};

    for (uint k0 = 0u; k0 < k_dim; k0 += BK) {
        for (uint s = 0u; s < 2u; ++s) {
            const uint ra = r_load + s * 64u;
            const uint gr = row0 + ra;
            const uint gc = col0 + ra;
            for (uint i = 0u; i < 8u; ++i) {
                uint gk = k0 + c_off + i;
                sA[ra * 40u + c_off + i] =
                    (gr < m_dim && gk < k_dim) ? __ldg(x + static_cast<ulong>(gr) * k_dim + gk) : 0u;
                sB[ra * 40u + c_off + i] =
                    (gc < n_dim && gk < k_dim) ? __ldg(w + static_cast<ulong>(gc) * k_dim + gk) : 0u;
            }
        }
        __syncthreads();
        for (uint kk = 0u; kk < BK; ++kk) {
            float bv[8];
            for (uint dc = 0u; dc < 8u; ++dc) bv[dc] = bf16_to_f32(sB[(c_base + dc) * 40u + kk]);
            for (uint dr = 0u; dr < 8u; ++dr) {
                float av = bf16_to_f32(sA[(r_base + dr) * 40u + kk]);
                for (uint dc = 0u; dc < 8u; ++dc) acc[dr * 8u + dc] = fmaf(av, bv[dc], acc[dr * 8u + dc]);
            }
        }
        __syncthreads();
    }
    for (uint dr = 0u; dr < 8u; ++dr) {
        uint gr = row0 + r_base + dr;
        if (gr >= m_dim) continue;
        for (uint dc = 0u; dc < 8u; ++dc) {
            uint gc = col0 + c_base + dc;
            if (gc >= n_dim) continue;
            float v = acc[dr * 8u + dc];
            if (has_bias != 0u) v += bf16_to_f32(bias[gc]);
            y[static_cast<ulong>(gr) * n_dim + gc] = f32_to_bf16(v);
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 3. MLX Affine Q8 / Q4 Matvec (M == 1): 2 rows/warp = 8 rows/block.
//    Parallel across K groups (100% warp lane utilization) with uint4/uint2 loads.
//    Grid: (ceil(N / 8), 1, 1), Block: (128, 1, 1).
// ---------------------------------------------------------------------------

TENSA_KERNEL_BOUNDS(128, 4) qmv_affine_8b(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    const bf16_t* bias,
    bf16_t* y,
    uint k_dim,
    uint n_dim,
    uint group_size,
    uint has_bias
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint row0 = (tgid * 4u + sgitg) * 2u;
    if (row0 >= n_dim) return;

    const uint num_groups = k_dim / group_size;
    const uint r0 = row0;
    const uint r1 = min(row0 + 1u, n_dim - 1u);

    const uchar* w0 = wq + static_cast<ulong>(r0) * static_cast<ulong>(k_dim);
    const uchar* w1 = wq + static_cast<ulong>(r1) * static_cast<ulong>(k_dim);
    const bf16_t* s0 = scales + static_cast<ulong>(r0) * static_cast<ulong>(num_groups);
    const bf16_t* s1 = scales + static_cast<ulong>(r1) * static_cast<ulong>(num_groups);
    const bf16_t* z0 = zeros + static_cast<ulong>(r0) * static_cast<ulong>(num_groups);
    const bf16_t* z1 = zeros + static_cast<ulong>(r1) * static_cast<ulong>(num_groups);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    const bool pow2_gs = (group_size >= 8u) && ((group_size & (group_size - 1u)) == 0u);
    const bool fast_vec = pow2_gs
        && ((k_dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w0) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(w1) & 7u) == 0u);

    if (fast_vec) {
        const uint gs_shift = static_cast<uint>(__ffs(static_cast<int>(group_size)) - 1);
        for (uint k = lane * 8u; k < k_dim; k += 256u) {
            const uint g = k >> gs_shift;
            const uint4 xr = __ldg(reinterpret_cast<const uint4*>(x + k));
            const float x0 = bf16_to_f32(xr.x & 0xffffu);
            const float x1 = bf16_to_f32(xr.x >> 16);
            const float x2 = bf16_to_f32(xr.y & 0xffffu);
            const float x3 = bf16_to_f32(xr.y >> 16);
            const float x4 = bf16_to_f32(xr.z & 0xffffu);
            const float x5 = bf16_to_f32(xr.z >> 16);
            const float x6 = bf16_to_f32(xr.w & 0xffffu);
            const float x7 = bf16_to_f32(xr.w >> 16);
            const float xsum = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));

            const uint2 p0 = __ldg(reinterpret_cast<const uint2*>(w0 + k));
            const float dot0 =
                fmaf(x0, float(p0.x & 0xffu),
                fmaf(x1, float((p0.x >> 8) & 0xffu),
                fmaf(x2, float((p0.x >> 16) & 0xffu),
                fmaf(x3, float(p0.x >> 24),
                fmaf(x4, float(p0.y & 0xffu),
                fmaf(x5, float((p0.y >> 8) & 0xffu),
                fmaf(x6, float((p0.y >> 16) & 0xffu),
                     x7 * float(p0.y >> 24))))))));
            acc0 = fmaf(dot0, bf16_to_f32(__ldg(s0 + g)), fmaf(xsum, bf16_to_f32(__ldg(z0 + g)), acc0));

            const uint2 p1 = __ldg(reinterpret_cast<const uint2*>(w1 + k));
            const float dot1 =
                fmaf(x0, float(p1.x & 0xffu),
                fmaf(x1, float((p1.x >> 8) & 0xffu),
                fmaf(x2, float((p1.x >> 16) & 0xffu),
                fmaf(x3, float(p1.x >> 24),
                fmaf(x4, float(p1.y & 0xffu),
                fmaf(x5, float((p1.y >> 8) & 0xffu),
                fmaf(x6, float((p1.y >> 16) & 0xffu),
                     x7 * float(p1.y >> 24))))))));
            acc1 = fmaf(dot1, bf16_to_f32(__ldg(s1 + g)), fmaf(xsum, bf16_to_f32(__ldg(z1 + g)), acc1));
        }
    } else {
        for (uint k = lane; k < k_dim; k += 32u) {
            const uint g = k / group_size;
            const float xv = bf16_to_f32(__ldg(x + k));
            acc0 = fmaf(xv, fmaf(float(__ldg(w0 + k)), bf16_to_f32(__ldg(s0 + g)), bf16_to_f32(__ldg(z0 + g))), acc0);
            acc1 = fmaf(xv, fmaf(float(__ldg(w1 + k)), bf16_to_f32(__ldg(s1 + g)), bf16_to_f32(__ldg(z1 + g))), acc1);
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        if (has_bias != 0u) {
            acc0 += bf16_to_f32(bias[r0]);
            acc1 += bf16_to_f32(bias[r1]);
        }
        y[row0] = f32_to_bf16(acc0);
        if (row0 + 1u < n_dim) y[row0 + 1u] = f32_to_bf16(acc1);
    }
}

TENSA_KERNEL_BOUNDS(128, 4) qmv_affine_4b(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    const bf16_t* bias,
    bf16_t* y,
    uint k_dim,
    uint n_dim,
    uint group_size,
    uint has_bias
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint row0 = (tgid * 4u + sgitg) * 2u;
    if (row0 >= n_dim) return;

    const uint num_groups = k_dim / group_size;
    const uint packed_cols = k_dim >> 1;
    const uint r0 = row0;
    const uint r1 = min(row0 + 1u, n_dim - 1u);

    const uchar* w0 = wq + static_cast<ulong>(r0) * static_cast<ulong>(packed_cols);
    const uchar* w1 = wq + static_cast<ulong>(r1) * static_cast<ulong>(packed_cols);
    const bf16_t* s0 = scales + static_cast<ulong>(r0) * static_cast<ulong>(num_groups);
    const bf16_t* s1 = scales + static_cast<ulong>(r1) * static_cast<ulong>(num_groups);
    const bf16_t* z0 = zeros + static_cast<ulong>(r0) * static_cast<ulong>(num_groups);
    const bf16_t* z1 = zeros + static_cast<ulong>(r1) * static_cast<ulong>(num_groups);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    const bool pow2_gs = (group_size >= 16u) && ((group_size & (group_size - 1u)) == 0u);
    const bool fast_vec32 = pow2_gs
        && (group_size >= 64u)
        && ((k_dim & 31u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w0) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w1) & 15u) == 0u);
    const bool fast_vec16 = pow2_gs
        && ((k_dim & 15u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w0) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(w1) & 7u) == 0u);

    if (fast_vec32) {
        const uint gs_shift = static_cast<uint>(__ffs(static_cast<int>(group_size)) - 1);
        for (uint k = lane * 32u; k < k_dim; k += 1024u) {
            const uint g = k >> gs_shift;
            const uint4 p0 = __ldg(reinterpret_cast<const uint4*>(w0 + (k >> 1)));
            const uint4 p1 = __ldg(reinterpret_cast<const uint4*>(w1 + (k >> 1)));
            const uint4 xa = __ldg(reinterpret_cast<const uint4*>(x + k));
            const uint4 xb = __ldg(reinterpret_cast<const uint4*>(x + k + 8u));
            const uint4 xc = __ldg(reinterpret_cast<const uint4*>(x + k + 16u));
            const uint4 xd = __ldg(reinterpret_cast<const uint4*>(x + k + 24u));
            const float xsum = (tensa_bf16_detail::bf16_sum_u4(xa) + tensa_bf16_detail::bf16_sum_u4(xb))
                             + (tensa_bf16_detail::bf16_sum_u4(xc) + tensa_bf16_detail::bf16_sum_u4(xd));
            const float d0 = (tensa_bf16_detail::q4_dot8_bias16(p0.x, xa) + tensa_bf16_detail::q4_dot8_bias16(p0.y, xb))
                           + (tensa_bf16_detail::q4_dot8_bias16(p0.z, xc) + tensa_bf16_detail::q4_dot8_bias16(p0.w, xd));
            const float d1 = (tensa_bf16_detail::q4_dot8_bias16(p1.x, xa) + tensa_bf16_detail::q4_dot8_bias16(p1.y, xb))
                           + (tensa_bf16_detail::q4_dot8_bias16(p1.z, xc) + tensa_bf16_detail::q4_dot8_bias16(p1.w, xd));
            const float sc0 = bf16_to_f32(__ldg(s0 + g)), zr0 = bf16_to_f32(__ldg(z0 + g));
            const float sc1 = bf16_to_f32(__ldg(s1 + g)), zr1 = bf16_to_f32(__ldg(z1 + g));
            acc0 = fmaf(d0, sc0, fmaf(xsum, fmaf(-16.0f, sc0, zr0), acc0));
            acc1 = fmaf(d1, sc1, fmaf(xsum, fmaf(-16.0f, sc1, zr1), acc1));
        }
    } else if (fast_vec16) {
        const uint gs_shift = static_cast<uint>(__ffs(static_cast<int>(group_size)) - 1);
        for (uint k = lane * 16u; k < k_dim; k += 512u) {
            const uint g = k >> gs_shift;
            const uint4 xa = __ldg(reinterpret_cast<const uint4*>(x + k));
            const uint4 xb = __ldg(reinterpret_cast<const uint4*>(x + k + 8u));
            const float x0 = bf16_to_f32(xa.x & 0xffffu), x1 = bf16_to_f32(xa.x >> 16);
            const float x2 = bf16_to_f32(xa.y & 0xffffu), x3 = bf16_to_f32(xa.y >> 16);
            const float x4 = bf16_to_f32(xa.z & 0xffffu), x5 = bf16_to_f32(xa.z >> 16);
            const float x6 = bf16_to_f32(xa.w & 0xffffu), x7 = bf16_to_f32(xa.w >> 16);
            const float x8 = bf16_to_f32(xb.x & 0xffffu), x9 = bf16_to_f32(xb.x >> 16);
            const float xa0 = bf16_to_f32(xb.y & 0xffffu), xa1 = bf16_to_f32(xb.y >> 16);
            const float xa2 = bf16_to_f32(xb.z & 0xffffu), xa3 = bf16_to_f32(xb.z >> 16);
            const float xa4 = bf16_to_f32(xb.w & 0xffffu), xa5 = bf16_to_f32(xb.w >> 16);
            const float xsum =
                (((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))) +
                (((x8 + x9) + (xa0 + xa1)) + ((xa2 + xa3) + (xa4 + xa5)));

            auto dot_q4x16 = [&](const uchar* wp) -> float {
                const uint2 p = __ldg(reinterpret_cast<const uint2*>(wp + (k >> 1)));
                float d0 =
                    fmaf(x0, float( p.x        & 0xFu),
                    fmaf(x1, float((p.x >>  4) & 0xFu),
                    fmaf(x2, float((p.x >>  8) & 0xFu),
                    fmaf(x3, float((p.x >> 12) & 0xFu),
                    fmaf(x4, float((p.x >> 16) & 0xFu),
                    fmaf(x5, float((p.x >> 20) & 0xFu),
                    fmaf(x6, float((p.x >> 24) & 0xFu),
                         x7 * float(p.x >> 28))))))));
                float d1 =
                    fmaf(x8,  float( p.y        & 0xFu),
                    fmaf(x9,  float((p.y >>  4) & 0xFu),
                    fmaf(xa0, float((p.y >>  8) & 0xFu),
                    fmaf(xa1, float((p.y >> 12) & 0xFu),
                    fmaf(xa2, float((p.y >> 16) & 0xFu),
                    fmaf(xa3, float((p.y >> 20) & 0xFu),
                    fmaf(xa4, float((p.y >> 24) & 0xFu),
                         xa5 * float(p.y >> 28))))))));
                return d0 + d1;
            };

            acc0 = fmaf(dot_q4x16(w0), bf16_to_f32(__ldg(s0 + g)), fmaf(xsum, bf16_to_f32(__ldg(z0 + g)), acc0));
            acc1 = fmaf(dot_q4x16(w1), bf16_to_f32(__ldg(s1 + g)), fmaf(xsum, bf16_to_f32(__ldg(z1 + g)), acc1));
        }
    } else {
        for (uint pb = lane; pb < packed_cols; pb += 32u) {
            const uint k = pb << 1;
            const uint g = k / group_size;
            const float x_lo = bf16_to_f32(__ldg(x + k));
            const float x_hi = bf16_to_f32(__ldg(x + k + 1u));
            const float xsum = x_lo + x_hi;
            uchar b0 = __ldg(w0 + pb);
            uchar b1 = __ldg(w1 + pb);
            acc0 = fmaf(fmaf(x_lo, float(b0 & 0xFu), x_hi * float(b0 >> 4)),
                        bf16_to_f32(__ldg(s0 + g)), fmaf(xsum, bf16_to_f32(__ldg(z0 + g)), acc0));
            acc1 = fmaf(fmaf(x_lo, float(b1 & 0xFu), x_hi * float(b1 >> 4)),
                        bf16_to_f32(__ldg(s1 + g)), fmaf(xsum, bf16_to_f32(__ldg(z1 + g)), acc1));
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        if (has_bias != 0u) {
            acc0 += bf16_to_f32(bias[r0]);
            acc1 += bf16_to_f32(bias[r1]);
        }
        y[row0] = f32_to_bf16(acc0);
        if (row0 + 1u < n_dim) y[row0 + 1u] = f32_to_bf16(acc1);
    }
}

// Register-tiled small-M 8-bit MLX affine QMV (2 <= M <= 4): 2 rows/warp = 8 rows/block.
// Grid: (ceil(N / 8), 1, 1), Block: (128, 1, 1).
TENSA_KERNEL_BOUNDS(128, 4) qmv_affine_8b_smallm(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint group_size,
    uint has_bias
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint row0 = (tgid * 4u + sgitg) * 2u;
    if (row0 >= n_dim) return;

    const uint num_groups = k_dim / group_size;
    const uint r0 = row0;
    const uint r1 = min(row0 + 1u, n_dim - 1u);

    const uchar* w0 = wq + static_cast<ulong>(r0) * static_cast<ulong>(k_dim);
    const uchar* w1 = wq + static_cast<ulong>(r1) * static_cast<ulong>(k_dim);
    const bf16_t* s0 = scales + static_cast<ulong>(r0) * static_cast<ulong>(num_groups);
    const bf16_t* s1 = scales + static_cast<ulong>(r1) * static_cast<ulong>(num_groups);
    const bf16_t* z0 = zeros + static_cast<ulong>(r0) * static_cast<ulong>(num_groups);
    const bf16_t* z1 = zeros + static_cast<ulong>(r1) * static_cast<ulong>(num_groups);

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    const bool pow2_gs = (group_size >= 8u) && ((group_size & (group_size - 1u)) == 0u);
    const bool fast_vec = pow2_gs
        && ((k_dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w0) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(w1) & 7u) == 0u);

    if (fast_vec) {
        const uint gs_shift = static_cast<uint>(__ffs(static_cast<int>(group_size)) - 1);
        for (uint k = lane * 8u; k < k_dim; k += 256u) {
            const uint g = k >> gs_shift;
            const float sc0 = bf16_to_f32(__ldg(s0 + g)), zr0 = bf16_to_f32(__ldg(z0 + g));
            const float sc1 = bf16_to_f32(__ldg(s1 + g)), zr1 = bf16_to_f32(__ldg(z1 + g));
            const uint2 p0 = __ldg(reinterpret_cast<const uint2*>(w0 + k));
            const uint2 p1 = __ldg(reinterpret_cast<const uint2*>(w1 + k));
            const float q00 = float(p0.x & 0xffu), q01 = float((p0.x >> 8) & 0xffu);
            const float q02 = float((p0.x >> 16) & 0xffu), q03 = float(p0.x >> 24);
            const float q04 = float(p0.y & 0xffu), q05 = float((p0.y >> 8) & 0xffu);
            const float q06 = float((p0.y >> 16) & 0xffu), q07 = float(p0.y >> 24);
            const float q10 = float(p1.x & 0xffu), q11 = float((p1.x >> 8) & 0xffu);
            const float q12 = float((p1.x >> 16) & 0xffu), q13 = float(p1.x >> 24);
            const float q14 = float(p1.y & 0xffu), q15 = float((p1.y >> 8) & 0xffu);
            const float q16 = float((p1.y >> 16) & 0xffu), q17 = float(p1.y >> 24);
            for (uint m = 0u; m < m_dim; ++m) {
                const uint4 xr = __ldg(reinterpret_cast<const uint4*>(x + static_cast<ulong>(m) * static_cast<ulong>(k_dim) + k));
                const float x0 = bf16_to_f32(xr.x & 0xffffu), x1 = bf16_to_f32(xr.x >> 16);
                const float x2 = bf16_to_f32(xr.y & 0xffffu), x3 = bf16_to_f32(xr.y >> 16);
                const float x4 = bf16_to_f32(xr.z & 0xffffu), x5 = bf16_to_f32(xr.z >> 16);
                const float x6 = bf16_to_f32(xr.w & 0xffffu), x7 = bf16_to_f32(xr.w >> 16);
                const float xsum = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
                const float dot0 =
                    fmaf(x0, q00, fmaf(x1, q01, fmaf(x2, q02, fmaf(x3, q03,
                    fmaf(x4, q04, fmaf(x5, q05, fmaf(x6, q06, x7 * q07)))))));
                const float dot1 =
                    fmaf(x0, q10, fmaf(x1, q11, fmaf(x2, q12, fmaf(x3, q13,
                    fmaf(x4, q14, fmaf(x5, q15, fmaf(x6, q16, x7 * q17)))))));
                acc0[m] = fmaf(dot0, sc0, fmaf(xsum, zr0, acc0[m]));
                acc1[m] = fmaf(dot1, sc1, fmaf(xsum, zr1, acc1[m]));
            }
        }
    } else {
        for (uint k = lane; k < k_dim; k += 32u) {
            const uint g = k / group_size;
            const float w0v = fmaf(float(__ldg(w0 + k)), bf16_to_f32(__ldg(s0 + g)), bf16_to_f32(__ldg(z0 + g)));
            const float w1v = fmaf(float(__ldg(w1 + k)), bf16_to_f32(__ldg(s1 + g)), bf16_to_f32(__ldg(z1 + g)));
            for (uint m = 0u; m < m_dim; ++m) {
                const float xv = bf16_to_f32(__ldg(x + static_cast<ulong>(m) * static_cast<ulong>(k_dim) + k));
                acc0[m] = fmaf(xv, w0v, acc0[m]);
                acc1[m] = fmaf(xv, w1v, acc1[m]);
            }
        }
    }

    for (uint m = 0u; m < m_dim; ++m) {
        float v0 = simd_sum(acc0[m]);
        float v1 = simd_sum(acc1[m]);
        if (lane == 0u) {
            if (has_bias != 0u) {
                v0 += bf16_to_f32(bias[r0]);
                v1 += bf16_to_f32(bias[r1]);
            }
            const ulong y_base = static_cast<ulong>(m) * static_cast<ulong>(n_dim);
            y[y_base + row0] = f32_to_bf16(v0);
            if (row0 + 1u < n_dim) y[y_base + row0 + 1u] = f32_to_bf16(v1);
        }
    }
}

// Compile-time M-specialized zero-.local 4-bit MLX affine QMV (`2 <= M <= 8`):
// 2 rows/warp = 8 rows/block. Keeping M_STATIC as a template parameter keeps every accumulator
// in pure SSA registers (0 bytes .local stack, zero spill!) and unrolls the inner M loop cleanly.
template <uint M_STATIC>
__device__ __forceinline__ void qmv_affine_4b_smallm_t(
    const bf16_t* x,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    const bf16_t* bias,
    bf16_t* y,
    uint k_dim,
    uint n_dim,
    uint group_size,
    uint has_bias,
    uint row0,
    uint lane
) {
    const uint num_groups = k_dim / group_size;
    const uint packed_cols = k_dim >> 1;
    const uint r0 = row0;
    const uint r1 = min(row0 + 1u, n_dim - 1u);

    const uchar* w0 = wq + static_cast<ulong>(r0) * static_cast<ulong>(packed_cols);
    const uchar* w1 = wq + static_cast<ulong>(r1) * static_cast<ulong>(packed_cols);
    const bf16_t* s0 = scales + static_cast<ulong>(r0) * static_cast<ulong>(num_groups);
    const bf16_t* s1 = scales + static_cast<ulong>(r1) * static_cast<ulong>(num_groups);
    const bf16_t* z0 = zeros + static_cast<ulong>(r0) * static_cast<ulong>(num_groups);
    const bf16_t* z1 = zeros + static_cast<ulong>(r1) * static_cast<ulong>(num_groups);

    float acc0[M_STATIC];
    float acc1[M_STATIC];
#pragma unroll
    for (uint m = 0u; m < M_STATIC; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    const bool pow2_gs = (group_size >= 16u) && ((group_size & (group_size - 1u)) == 0u);
    const bool fast_vec32 = pow2_gs
        && (group_size >= 64u)
        && ((k_dim & 31u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w0) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w1) & 15u) == 0u);
    const bool fast_vec16 = pow2_gs
        && ((k_dim & 15u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w0) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(w1) & 7u) == 0u);

    if (fast_vec32) {
        const uint gs_shift = static_cast<uint>(__ffs(static_cast<int>(group_size)) - 1);
        for (uint k = lane * 32u; k < k_dim; k += 1024u) {
            const uint g = k >> gs_shift;
            const float sc0 = bf16_to_f32(__ldg(s0 + g)), zr0 = fmaf(-16.0f, sc0, bf16_to_f32(__ldg(z0 + g)));
            const float sc1 = bf16_to_f32(__ldg(s1 + g)), zr1 = fmaf(-16.0f, sc1, bf16_to_f32(__ldg(z1 + g)));
            const uint4 p0 = __ldg(reinterpret_cast<const uint4*>(w0 + (k >> 1)));
            const uint4 p1 = __ldg(reinterpret_cast<const uint4*>(w1 + (k >> 1)));
#pragma unroll
            for (uint m = 0u; m < M_STATIC; ++m) {
                const bf16_t* xm = x + static_cast<ulong>(m) * static_cast<ulong>(k_dim) + k;
                const uint4 xa = __ldg(reinterpret_cast<const uint4*>(xm));
                const uint4 xb = __ldg(reinterpret_cast<const uint4*>(xm + 8u));
                const uint4 xc = __ldg(reinterpret_cast<const uint4*>(xm + 16u));
                const uint4 xd = __ldg(reinterpret_cast<const uint4*>(xm + 24u));
                const float xsum = (tensa_bf16_detail::bf16_sum_u4(xa) + tensa_bf16_detail::bf16_sum_u4(xb))
                                 + (tensa_bf16_detail::bf16_sum_u4(xc) + tensa_bf16_detail::bf16_sum_u4(xd));
                const float d0 = (tensa_bf16_detail::q4_dot8_bias16(p0.x, xa) + tensa_bf16_detail::q4_dot8_bias16(p0.y, xb))
                               + (tensa_bf16_detail::q4_dot8_bias16(p0.z, xc) + tensa_bf16_detail::q4_dot8_bias16(p0.w, xd));
                const float d1 = (tensa_bf16_detail::q4_dot8_bias16(p1.x, xa) + tensa_bf16_detail::q4_dot8_bias16(p1.y, xb))
                               + (tensa_bf16_detail::q4_dot8_bias16(p1.z, xc) + tensa_bf16_detail::q4_dot8_bias16(p1.w, xd));
                acc0[m] = fmaf(d0, sc0, fmaf(xsum, zr0, acc0[m]));
                acc1[m] = fmaf(d1, sc1, fmaf(xsum, zr1, acc1[m]));
            }
        }
    } else if (fast_vec16) {
        const uint gs_shift = static_cast<uint>(__ffs(static_cast<int>(group_size)) - 1);
        for (uint k = lane * 16u; k < k_dim; k += 512u) {
            const uint g = k >> gs_shift;
            const float sc0 = bf16_to_f32(__ldg(s0 + g)), zr0 = fmaf(-16.0f, sc0, bf16_to_f32(__ldg(z0 + g)));
            const float sc1 = bf16_to_f32(__ldg(s1 + g)), zr1 = fmaf(-16.0f, sc1, bf16_to_f32(__ldg(z1 + g)));
            const uint2 p0 = __ldg(reinterpret_cast<const uint2*>(w0 + (k >> 1)));
            const uint2 p1 = __ldg(reinterpret_cast<const uint2*>(w1 + (k >> 1)));
#pragma unroll
            for (uint m = 0u; m < M_STATIC; ++m) {
                const bf16_t* xm = x + static_cast<ulong>(m) * static_cast<ulong>(k_dim) + k;
                const uint4 xa = __ldg(reinterpret_cast<const uint4*>(xm));
                const uint4 xb = __ldg(reinterpret_cast<const uint4*>(xm + 8u));
                const float xsum = tensa_bf16_detail::bf16_sum_u4(xa) + tensa_bf16_detail::bf16_sum_u4(xb);
                const float d0 = tensa_bf16_detail::q4_dot8_bias16(p0.x, xa) + tensa_bf16_detail::q4_dot8_bias16(p0.y, xb);
                const float d1 = tensa_bf16_detail::q4_dot8_bias16(p1.x, xa) + tensa_bf16_detail::q4_dot8_bias16(p1.y, xb);
                acc0[m] = fmaf(d0, sc0, fmaf(xsum, zr0, acc0[m]));
                acc1[m] = fmaf(d1, sc1, fmaf(xsum, zr1, acc1[m]));
            }
        }
    } else {
        for (uint pb = lane; pb < packed_cols; pb += 32u) {
            const uint k = pb << 1;
            const uint g = k / group_size;
            const float sc0 = bf16_to_f32(__ldg(s0 + g)), zr0 = bf16_to_f32(__ldg(z0 + g));
            const float sc1 = bf16_to_f32(__ldg(s1 + g)), zr1 = bf16_to_f32(__ldg(z1 + g));
            const uchar b0 = __ldg(w0 + pb);
            const uchar b1 = __ldg(w1 + pb);
            const float w0l = fmaf(float(b0 & 0xFu), sc0, zr0), w0h = fmaf(float(b0 >> 4), sc0, zr0);
            const float w1l = fmaf(float(b1 & 0xFu), sc1, zr1), w1h = fmaf(float(b1 >> 4), sc1, zr1);
#pragma unroll
            for (uint m = 0u; m < M_STATIC; ++m) {
                const ulong x_off = static_cast<ulong>(m) * static_cast<ulong>(k_dim) + k;
                const float x_lo = bf16_to_f32(__ldg(x + x_off));
                const float x_hi = bf16_to_f32(__ldg(x + x_off + 1u));
                acc0[m] = fmaf(x_lo, w0l, fmaf(x_hi, w0h, acc0[m]));
                acc1[m] = fmaf(x_lo, w1l, fmaf(x_hi, w1h, acc1[m]));
            }
        }
    }

#pragma unroll
    for (uint m = 0u; m < M_STATIC; ++m) {
        float v0 = simd_sum(acc0[m]);
        float v1 = simd_sum(acc1[m]);
        if (lane == 0u) {
            if (has_bias != 0u) {
                v0 += bf16_to_f32(bias[r0]);
                v1 += bf16_to_f32(bias[r1]);
            }
            const ulong y_base = static_cast<ulong>(m) * static_cast<ulong>(n_dim);
            y[y_base + row0] = f32_to_bf16(v0);
            if (row0 + 1u < n_dim) y[y_base + row0 + 1u] = f32_to_bf16(v1);
        }
    }
}

// Register-tiled small-M 4-bit MLX affine QMV (2 <= M <= 8): 2 rows/warp = 8 rows/block.
// Grid: (ceil(N / 8), 1, 1), Block: (128, 1, 1).
TENSA_KERNEL_BOUNDS(128, 2) qmv_affine_4b_smallm(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint group_size,
    uint has_bias
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint row0 = (tgid * 4u + sgitg) * 2u;
    if (row0 >= n_dim) return;
    switch (m_dim) {
        case 2u: qmv_affine_4b_smallm_t<2u>(x, wq, scales, zeros, bias, y, k_dim, n_dim, group_size, has_bias, row0, lane); break;
        case 3u: qmv_affine_4b_smallm_t<3u>(x, wq, scales, zeros, bias, y, k_dim, n_dim, group_size, has_bias, row0, lane); break;
        case 4u: qmv_affine_4b_smallm_t<4u>(x, wq, scales, zeros, bias, y, k_dim, n_dim, group_size, has_bias, row0, lane); break;
        case 5u: qmv_affine_4b_smallm_t<5u>(x, wq, scales, zeros, bias, y, k_dim, n_dim, group_size, has_bias, row0, lane); break;
        case 6u: qmv_affine_4b_smallm_t<6u>(x, wq, scales, zeros, bias, y, k_dim, n_dim, group_size, has_bias, row0, lane); break;
        case 7u: qmv_affine_4b_smallm_t<7u>(x, wq, scales, zeros, bias, y, k_dim, n_dim, group_size, has_bias, row0, lane); break;
        case 8u: qmv_affine_4b_smallm_t<8u>(x, wq, scales, zeros, bias, y, k_dim, n_dim, group_size, has_bias, row0, lane); break;
        default: break;
    }
}

// Compile-time M-specialized zero-.local medium-M 4-bit MLX affine QMV (9 <= M <= 16):
// 1 row/warp = 4 rows/block, pure register accumulators (zero .local spill).
template <uint M_STATIC>
__device__ __forceinline__ void qmv_affine_4b_medm_t(
    const bf16_t* x,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    const bf16_t* bias,
    bf16_t* y,
    uint k_dim,
    uint n_dim,
    uint group_size,
    uint has_bias,
    uint row,
    uint lane
) {
    const uint num_groups = k_dim / group_size;
    const uint packed_cols = k_dim >> 1;
    const uchar* w0 = wq + static_cast<ulong>(row) * static_cast<ulong>(packed_cols);
    const bf16_t* s0 = scales + static_cast<ulong>(row) * static_cast<ulong>(num_groups);
    const bf16_t* z0 = zeros + static_cast<ulong>(row) * static_cast<ulong>(num_groups);

    float acc[M_STATIC];
#pragma unroll
    for (uint m = 0u; m < M_STATIC; ++m) acc[m] = 0.0f;

    const bool pow2_gs = (group_size >= 16u) && ((group_size & (group_size - 1u)) == 0u);
    const bool fast_vec32 = pow2_gs
        && (group_size >= 64u)
        && ((k_dim & 31u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w0) & 15u) == 0u);
    const bool fast_vec16 = pow2_gs
        && ((k_dim & 15u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w0) & 7u) == 0u);

    if (fast_vec32) {
        const uint gs_shift = static_cast<uint>(__ffs(static_cast<int>(group_size)) - 1);
        for (uint k = lane * 32u; k < k_dim; k += 1024u) {
            const uint g = k >> gs_shift;
            const float sc0 = bf16_to_f32(__ldg(s0 + g)), zr0 = fmaf(-16.0f, sc0, bf16_to_f32(__ldg(z0 + g)));
            const uint4 p0 = __ldg(reinterpret_cast<const uint4*>(w0 + (k >> 1)));
#pragma unroll
            for (uint m = 0u; m < M_STATIC; ++m) {
                const bf16_t* xm = x + static_cast<ulong>(m) * static_cast<ulong>(k_dim) + k;
                const uint4 xa = __ldg(reinterpret_cast<const uint4*>(xm));
                const uint4 xb = __ldg(reinterpret_cast<const uint4*>(xm + 8u));
                const uint4 xc = __ldg(reinterpret_cast<const uint4*>(xm + 16u));
                const uint4 xd = __ldg(reinterpret_cast<const uint4*>(xm + 24u));
                const float xsum = (tensa_bf16_detail::bf16_sum_u4(xa) + tensa_bf16_detail::bf16_sum_u4(xb))
                                 + (tensa_bf16_detail::bf16_sum_u4(xc) + tensa_bf16_detail::bf16_sum_u4(xd));
                const float d0 = (tensa_bf16_detail::q4_dot8_bias16(p0.x, xa) + tensa_bf16_detail::q4_dot8_bias16(p0.y, xb))
                               + (tensa_bf16_detail::q4_dot8_bias16(p0.z, xc) + tensa_bf16_detail::q4_dot8_bias16(p0.w, xd));
                acc[m] = fmaf(d0, sc0, fmaf(xsum, zr0, acc[m]));
            }
        }
    } else if (fast_vec16) {
        const uint gs_shift = static_cast<uint>(__ffs(static_cast<int>(group_size)) - 1);
        for (uint k = lane * 16u; k < k_dim; k += 512u) {
            const uint g = k >> gs_shift;
            const float sc0 = bf16_to_f32(__ldg(s0 + g)), zr0 = fmaf(-16.0f, sc0, bf16_to_f32(__ldg(z0 + g)));
            const uint2 p0 = __ldg(reinterpret_cast<const uint2*>(w0 + (k >> 1)));
#pragma unroll
            for (uint m = 0u; m < M_STATIC; ++m) {
                const bf16_t* xm = x + static_cast<ulong>(m) * static_cast<ulong>(k_dim) + k;
                const uint4 xa = __ldg(reinterpret_cast<const uint4*>(xm));
                const uint4 xb = __ldg(reinterpret_cast<const uint4*>(xm + 8u));
                const float xsum = tensa_bf16_detail::bf16_sum_u4(xa) + tensa_bf16_detail::bf16_sum_u4(xb);
                const float d0 = tensa_bf16_detail::q4_dot8_bias16(p0.x, xa) + tensa_bf16_detail::q4_dot8_bias16(p0.y, xb);
                acc[m] = fmaf(d0, sc0, fmaf(xsum, zr0, acc[m]));
            }
        }
    } else {
        for (uint pb = lane; pb < packed_cols; pb += 32u) {
            const uint k = pb << 1;
            const uint g = k / group_size;
            const float sc0 = bf16_to_f32(__ldg(s0 + g)), zr0 = bf16_to_f32(__ldg(z0 + g));
            const uchar b0 = __ldg(w0 + pb);
            const float w0l = fmaf(float(b0 & 0xFu), sc0, zr0), w0h = fmaf(float(b0 >> 4), sc0, zr0);
#pragma unroll
            for (uint m = 0u; m < M_STATIC; ++m) {
                const ulong x_off = static_cast<ulong>(m) * static_cast<ulong>(k_dim) + k;
                const float x_lo = bf16_to_f32(__ldg(x + x_off));
                const float x_hi = bf16_to_f32(__ldg(x + x_off + 1u));
                acc[m] = fmaf(x_lo, w0l, fmaf(x_hi, w0h, acc[m]));
            }
        }
    }

#pragma unroll
    for (uint m = 0u; m < M_STATIC; ++m) {
        float v0 = simd_sum(acc[m]);
        if (lane == 0u) {
            if (has_bias != 0u) v0 += bf16_to_f32(bias[row]);
            y[static_cast<ulong>(m) * static_cast<ulong>(n_dim) + row] = f32_to_bf16(v0);
        }
    }
}

// Register-tiled medium-M 4-bit MLX affine QMV (9 <= M <= 16): 1 row/warp = 4 rows/block.
// Saturates 188-SM Blackwell GPUs at B=9..16 (`ceil(N/4)` blocks, 1x weight load across M rows)
// where `qmm_affine_4b` (`BN=64`) leaves 55%-83% of SMs idle.
// Grid: (ceil(N / 4), 1, 1), Block: (128, 1, 1).
TENSA_KERNEL_BOUNDS(128, 2) qmv_affine_4b_medm(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint group_size,
    uint has_bias
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint row = tgid * 4u + sgitg;
    if (row >= n_dim) return;
    switch (m_dim) {
        case  9u: qmv_affine_4b_medm_t< 9u>(x, wq, scales, zeros, bias, y, k_dim, n_dim, group_size, has_bias, row, lane); break;
        case 10u: qmv_affine_4b_medm_t<10u>(x, wq, scales, zeros, bias, y, k_dim, n_dim, group_size, has_bias, row, lane); break;
        case 11u: qmv_affine_4b_medm_t<11u>(x, wq, scales, zeros, bias, y, k_dim, n_dim, group_size, has_bias, row, lane); break;
        case 12u: qmv_affine_4b_medm_t<12u>(x, wq, scales, zeros, bias, y, k_dim, n_dim, group_size, has_bias, row, lane); break;
        case 13u: qmv_affine_4b_medm_t<13u>(x, wq, scales, zeros, bias, y, k_dim, n_dim, group_size, has_bias, row, lane); break;
        case 14u: qmv_affine_4b_medm_t<14u>(x, wq, scales, zeros, bias, y, k_dim, n_dim, group_size, has_bias, row, lane); break;
        case 15u: qmv_affine_4b_medm_t<15u>(x, wq, scales, zeros, bias, y, k_dim, n_dim, group_size, has_bias, row, lane); break;
        case 16u: qmv_affine_4b_medm_t<16u>(x, wq, scales, zeros, bias, y, k_dim, n_dim, group_size, has_bias, row, lane); break;
        default: break;
    }
}

// ---------------------------------------------------------------------------
// 4a. MLX Affine Q8 / Q4 Batched GEMM (small M < 64): 32x64x32, 4 warps = 128 threads.
//     Grid: (ceil(N / 64), ceil(M / 32), 1), Block: (128, 1, 1).
// ---------------------------------------------------------------------------

template <int BITS>
__device__ __forceinline__ void qmm_small_impl(
    const bf16_t* x,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint group_size,
    uint has_bias,
    uint3 tgid,
    uint out_stride = 0u
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;

    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint num_groups = k_dim / group_size;
    const uint packed_cols = (k_dim >> 3) * BITS;
    const bool fast_group = (group_size >= 8u) && ((group_size & (group_size - 1u)) == 0u)
        && ((k_dim & 7u) == 0u)
        && ((BITS == 5 || BITS == 6)
            || ((reinterpret_cast<size_t>(wq) & ((BITS == 8) ? 7u : 3u)) == 0u));
    const uint gs_shift = fast_group ? static_cast<uint>(__ffs(static_cast<int>(group_size)) - 1) : 0u;
    const bool x_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(x) & 15u) == 0u);

    const uint r_load = tid >> 2;  // 0..31
    const uint c4 = tid & 3u;      // 0..3
    const uint c_off = c4 << 3;    // 0, 8, 16, 24

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint4 sA[2][BM * 4u];
    __shared__ uint4 sB[2][BN * 4u];

    const uint warp_m_row = (sgitg >> 1) * 16u;
    const uint warp_n_row = (sgitg & 1u) * 32u;
    float c[1][4][4] = {{{0.f}}};

    const uint num_k = (k_dim + BK - 1u) / BK;
    if (num_k == 0u) return;

    const uint gr_a = row0 + r_load;
    const uint safe_gr_a = min(gr_a, m_dim - 1u);
    const uint gc_b0 = col0 + r_load;
    const uint gc_b1 = col0 + r_load + 32u;
    const bool a_ok = (gr_a < m_dim);
    const bool b0_ok = (gc_b0 < n_dim);
    const bool b1_ok = (gc_b1 < n_dim);
    const bf16_t* x_row = x + static_cast<ulong>(safe_gr_a) * static_cast<ulong>(k_dim);
    const uchar* w_row0 = b0_ok ? (wq + static_cast<ulong>(gc_b0) * static_cast<ulong>(packed_cols)) : nullptr;
    const uchar* w_row1 = b1_ok ? (wq + static_cast<ulong>(gc_b1) * static_cast<ulong>(packed_cols)) : nullptr;
    const bf16_t* s_row0 = b0_ok ? (scales + static_cast<ulong>(gc_b0) * static_cast<ulong>(num_groups)) : nullptr;
    const bf16_t* s_row1 = b1_ok ? (scales + static_cast<ulong>(gc_b1) * static_cast<ulong>(num_groups)) : nullptr;
    const bf16_t* z_row0 = b0_ok ? (zeros + static_cast<ulong>(gc_b0) * static_cast<ulong>(num_groups)) : nullptr;
    const bf16_t* z_row1 = b1_ok ? (zeros + static_cast<ulong>(gc_b1) * static_cast<ulong>(num_groups)) : nullptr;
    const uint sw_0 = tensa_bf16_detail::swizzle_c4(r_load, c4);
    const uint sw_1 = tensa_bf16_detail::swizzle_c4(r_load + 32u, c4);

    auto load_stage = [&](uint kt, uint st) {
        const uint k0 = kt * BK;
        const bool k_ok = (k0 + c_off < k_dim);
        const uint safe_kc = k_ok ? (k0 + c_off) : 0u;
        if (x_vec) {
            tensa_cp_async_16_z(sA[st] + sw_0, x_row + safe_kc, a_ok && k_ok);
        } else {
            tensa_bf16_detail::load_bf16_row_scalar_to_u4(
                sA[st] + sw_0, x_row, k0 + c_off, k_dim, a_ok
            );
        }
        sB[st][sw_0] = b0_ok
            ? tensa_bf16_detail::dequant_8_to_bf16_u4<BITS>(
                w_row0, s_row0, z_row0, k0 + c_off, k_dim, group_size, gs_shift, fast_group
            )
            : make_uint4(0u, 0u, 0u, 0u);
        sB[st][sw_1] = b1_ok
            ? tensa_bf16_detail::dequant_8_to_bf16_u4<BITS>(
                w_row1, s_row1, z_row1, k0 + c_off, k_dim, group_size, gs_shift, fast_group
            )
            : make_uint4(0u, 0u, 0u, 0u);
    };

    load_stage(0u, 0u);
    tensa_cp_async_commit();
    tensa_cp_async_wait<0>();
    __syncthreads();

    uint cur = 0u;
    for (uint kt = 0u; kt < num_k; ++kt) {
        const uint nxt = cur ^ 1u;
        if (kt + 1u < num_k) {
            load_stage(kt + 1u, nxt);
            tensa_cp_async_commit();
        }
        tensa_bf16_detail::mma_warp_k32<1>(sA[cur], sB[cur], warp_m_row, warp_n_row, lane, c);
        if (kt + 1u < num_k) {
            tensa_cp_async_wait<0>();
            __syncthreads();
        }
        cur = nxt;
    }

    tensa_bf16_detail::store_warp_mma_bf16<1>(
        y, bias, row0, col0, warp_m_row, warp_n_row, m_dim, n_dim, has_bias, lane, c, out_stride
    );
#else
    __shared__ ushort sA[BM * 40u];
    __shared__ ushort sB[BN * 40u];
    const uint r_base = (tid / 16u) * 4u;
    const uint c_base = (tid % 16u) * 4u;
    float acc[16] = {0.f};

    for (uint k0 = 0u; k0 < k_dim; k0 += BK) {
        const uint gr = row0 + r_load;
        for (uint i = 0u; i < 8u; ++i) {
            uint gk = k0 + c_off + i;
            sA[r_load * 40u + c_off + i] =
                (gr < m_dim && gk < k_dim) ? __ldg(x + static_cast<ulong>(gr) * k_dim + gk) : 0u;
        }
        for (uint s = 0u; s < 2u; ++s) {
            const uint rb = r_load + s * 32u;
            const uint gc = col0 + rb;
            uint4 dq = (gc < n_dim)
                ? tensa_bf16_detail::dequant_8_to_bf16_u4<BITS>(
                    wq + static_cast<ulong>(gc) * packed_cols,
                    scales + static_cast<ulong>(gc) * num_groups,
                    zeros + static_cast<ulong>(gc) * num_groups,
                    k0 + c_off, k_dim, group_size, gs_shift, fast_group)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sB + rb * 40u + c_off) = dq;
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
    const uint ld = (out_stride != 0u) ? out_stride : n_dim;
    for (uint dr = 0u; dr < 4u; ++dr) {
        uint gr = row0 + r_base + dr;
        if (gr >= m_dim) continue;
        for (uint dc = 0u; dc < 4u; ++dc) {
            uint gc = col0 + c_base + dc;
            if (gc >= n_dim) continue;
            float v = acc[dr * 4u + dc];
            if (has_bias != 0u) v += bf16_to_f32(bias[gc]);
            y[static_cast<ulong>(gr) * static_cast<ulong>(ld) + gc] = f32_to_bf16(v);
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// 4a-bis. MLX Affine Q4 Batched-Decode Tensor Core GEMM (6 <= M <= 32, K % 64 == 0, gs >= 32):
//         16x32x64 tile, 4 warps = 128 threads (2N x 2K warp-split-K), 2-stage cp.async +
//         32B/row full-sector coalesced uint2 weight loads + zero-I2F magic-float dequant +
//         ldmatrix.x4 + mma.m16n8k16 (14 KiB SMEM, 6 CTAs/SM).
// ---------------------------------------------------------------------------
// 4a-bis. MLX Affine Q4 Batched-Decode Tensor Core GEMM (6 <= M <= 32, K % 64 == 0, gs >= 32):
//         Marlin-style 3-stage `cp.async` pipeline on BOTH A (BF16) and packed 4-bit W (`sWq`,
//         4x smaller SMEM = 11 KiB total -> 8+ CTA/SM) + zero-stall in-register BF16x2 dequant
//         (`sub.rn.bf16x2` + `fma.rn.bf16x2` on SM90+/SM120a, magic-float on SM80/SM89) directly
//         feeding `mma.sync.m16n8k16.bf16` (zero `sB` SMEM, zero B `ldmatrix`, zero HBM stall!).
//         Grid: (ceil(N / 32), ceil(M / 16), 1), Block: (128, 1, 1).
// ---------------------------------------------------------------------------
TENSA_KERNEL_BOUNDS(128, 4) qmm_affine_4b_m16_tc(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint group_size,
    uint has_bias
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint BM = 16u;
    constexpr uint BN = 32u;
    constexpr uint BK = 64u;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint wn = warp_id & 1u;
    const uint wk = warp_id >> 1;

    const uint num_groups = k_dim / group_size;
    const uint packed_cols = k_dim >> 1;
    const uint gs_shift = static_cast<uint>(__ffs(static_cast<int>(group_size)) - 1);
    const bool x_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(x) & 15u) == 0u);
    const bool w_vec = ((packed_cols & 15u) == 0u) && ((reinterpret_cast<size_t>(wq) & 15u) == 0u);

    __shared__ uint4 sA[3][2][BM * 4u];
    __shared__ uint4 sWq[3][BN * 2u];
    __shared__ float sRed[BM * BN];

    float c[2][4] = {{0.f}};
    const uint num_k = (k_dim + BK - 1u) / BK;
    if (num_k == 0u) return;

    // A[16, 64]: 128 threads -> 16 rows x 8 uint4 (kh=0..1, c4=0..3), 128B/row coalesced.
    const uint ar = tid >> 3;
    const uint ac8 = tid & 7u;
    const uint a_kh = ac8 >> 2;
    const uint a_c4 = ac8 & 3u;
    const uint a_off = ac8 << 3;
    const uint gr_a = row0 + ar;
    const bool a_ok = (gr_a < m_dim);
    const bf16_t* x_row = x + static_cast<ulong>(a_ok ? gr_a : 0u) * static_cast<ulong>(k_dim);
    const uint sw_a = tensa_bf16_detail::swizzle_c4(ar, a_c4);

    // Wq[32, 32B]: threads 0..63 load 32 rows x 2 uint4 (2 threads/row x 16B = 32B FULL SECTOR!).
    const uint br = tid >> 1;
    const uint b_kh = tid & 1u;
    const uint gc_b = col0 + br;
    const bool b_load = (tid < 64u);
    const bool b_ok = b_load && (gc_b < n_dim);
    const uchar* w_row = b_ok ? (wq + static_cast<ulong>(gc_b) * static_cast<ulong>(packed_cols)) : nullptr;
    const uint sw_b = tensa_bf16_detail::swizzle_wq_c2(br, b_kh);

    auto load_stage = [&](uint kt, uint st) {
        const uint k0 = kt * BK;
        const bool ka_ok = (k0 + a_off < k_dim);
        if (x_vec) {
            tensa_cp_async_16_z(sA[st][a_kh] + sw_a, x_row + (ka_ok ? (k0 + a_off) : 0u), a_ok && ka_ok);
        } else {
            tensa_bf16_detail::load_bf16_row_scalar_to_u4(sA[st][a_kh] + sw_a, x_row, k0 + a_off, k_dim, a_ok);
        }
        if (b_load) {
            const uint b_byte_off = (k0 >> 1) + (b_kh << 4);
            const bool kb_ok = (b_byte_off < packed_cols);
            if (w_vec) {
                tensa_cp_async_16_z(sWq[st] + sw_b, w_row + (kb_ok ? b_byte_off : 0u), b_ok && kb_ok);
            } else {
                tensa_bf16_detail::load_q4_16b_scalar_to_u4(sWq[st] + sw_b, w_row, b_byte_off, packed_cols, b_ok);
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
    const bool gc0_ok = (gc0 < n_dim);
    const bool gc1_ok = (gc1 < n_dim);
    const bf16_t* s_row0 = gc0_ok ? (scales + static_cast<ulong>(gc0) * static_cast<ulong>(num_groups)) : nullptr;
    const bf16_t* z_row0 = gc0_ok ? (zeros + static_cast<ulong>(gc0) * static_cast<ulong>(num_groups)) : nullptr;
    const bf16_t* s_row1 = gc1_ok ? (scales + static_cast<ulong>(gc1) * static_cast<ulong>(num_groups)) : nullptr;
    const bf16_t* z_row1 = gc1_ok ? (zeros + static_cast<ulong>(gc1) * static_cast<ulong>(num_groups)) : nullptr;
    const uint sw_r0 = tensa_bf16_detail::swizzle_wq_c2(warp_n_row + gid, wk);
    const uint sw_r1 = tensa_bf16_detail::swizzle_wq_c2(warp_n_row + 8u + gid, wk);

    uint cached_g = 0xFFFFFFFFu;
    tensa_bf16_detail::Q4DequantScale dq0 = tensa_bf16_detail::make_q4_dequant_scale(0u, 0u);
    tensa_bf16_detail::Q4DequantScale dq1 = tensa_bf16_detail::make_q4_dequant_scale(0u, 0u);

    uint st = 0u;
    for (uint kt = 0u; kt < num_k; ++kt) {
        uint st2 = st + 2u;
        if (st2 >= 3u) st2 -= 3u;
        if (kt + 2u < num_k) load_stage(kt + 2u, st2);
        tensa_cp_async_commit();

        const uint g = (kt * BK + (wk << 5)) >> gs_shift;
        if (g != cached_g) {
            const bool g_ok = (g < num_groups);
            dq0 = tensa_bf16_detail::make_q4_dequant_scale(
                (gc0_ok && g_ok) ? __ldg(s_row0 + g) : 0u,
                (gc0_ok && g_ok) ? __ldg(z_row0 + g) : 0u
            );
            dq1 = tensa_bf16_detail::make_q4_dequant_scale(
                (gc1_ok && g_ok) ? __ldg(s_row1 + g) : 0u,
                (gc1_ok && g_ok) ? __ldg(z_row1 + g) : 0u
            );
            cached_g = g;
        }

        uint a0[4], a1[4];
        tensa_ldmatrix_x4(a0, sA[st][wk] + tensa_bf16_detail::swizzle_c4(a_row_off, a_c4_off));
        tensa_ldmatrix_x4(a1, sA[st][wk] + tensa_bf16_detail::swizzle_c4(a_row_off, 2u + a_c4_off));
        const uint4 w0 = sWq[st][sw_r0];
        const uint4 w1 = sWq[st][sw_r1];
        {
            const uint bf0[2] = {
                tensa_bf16_detail::dequant_q4_byte_to_bf16x2((w0.x >> b_shift) & 0xFFu, dq0),
                tensa_bf16_detail::dequant_q4_byte_to_bf16x2((w0.y >> b_shift) & 0xFFu, dq0)
            };
            const uint bf1[2] = {
                tensa_bf16_detail::dequant_q4_byte_to_bf16x2((w1.x >> b_shift) & 0xFFu, dq1),
                tensa_bf16_detail::dequant_q4_byte_to_bf16x2((w1.y >> b_shift) & 0xFFu, dq1)
            };
            tensa_mma_m16n8k16_bf16(c[0], a0, bf0, c[0]);
            tensa_mma_m16n8k16_bf16(c[1], a0, bf1, c[1]);
        }
        {
            const uint bf0[2] = {
                tensa_bf16_detail::dequant_q4_byte_to_bf16x2((w0.z >> b_shift) & 0xFFu, dq0),
                tensa_bf16_detail::dequant_q4_byte_to_bf16x2((w0.w >> b_shift) & 0xFFu, dq0)
            };
            const uint bf1[2] = {
                tensa_bf16_detail::dequant_q4_byte_to_bf16x2((w1.z >> b_shift) & 0xFFu, dq1),
                tensa_bf16_detail::dequant_q4_byte_to_bf16x2((w1.w >> b_shift) & 0xFFu, dq1)
            };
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
        const bool aligned_pairs = ((n_dim & 1u) == 0u) && ((reinterpret_cast<size_t>(y) & 3u) == 0u);
        const uint r0 = row0 + gid;
        const uint r1 = r0 + 8u;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const uint lc = warp_n_row + static_cast<uint>(ni) * 8u + tid4 * 2u;
            const uint cc = col0 + lc;
            const float v00 = c[ni][0] + sRed[gid * BN + lc];
            const float v01 = c[ni][1] + sRed[gid * BN + lc + 1u];
            const float v10 = c[ni][2] + sRed[(gid + 8u) * BN + lc];
            const float v11 = c[ni][3] + sRed[(gid + 8u) * BN + lc + 1u];
            if (cc + 1u < n_dim) {
                const float bv0 = (has_bias != 0u) ? bf16_to_f32(__ldg(bias + cc)) : 0.0f;
                const float bv1 = (has_bias != 0u) ? bf16_to_f32(__ldg(bias + cc + 1u)) : 0.0f;
                if (r0 < m_dim) {
                    const uint packed = tensa_f32x2_to_bf16x2(v00 + bv0, v01 + bv1);
                    bf16_t* dst = y + static_cast<ulong>(r0) * static_cast<ulong>(n_dim) + cc;
                    if (aligned_pairs) *reinterpret_cast<uint*>(dst) = packed;
                    else { dst[0] = static_cast<ushort>(packed & 0xffffu); dst[1] = static_cast<ushort>(packed >> 16); }
                }
                if (r1 < m_dim) {
                    const uint packed = tensa_f32x2_to_bf16x2(v10 + bv0, v11 + bv1);
                    bf16_t* dst = y + static_cast<ulong>(r1) * static_cast<ulong>(n_dim) + cc;
                    if (aligned_pairs) *reinterpret_cast<uint*>(dst) = packed;
                    else { dst[0] = static_cast<ushort>(packed & 0xffffu); dst[1] = static_cast<ushort>(packed >> 16); }
                }
            } else if (cc < n_dim) {
                const float bv0 = (has_bias != 0u) ? bf16_to_f32(__ldg(bias + cc)) : 0.0f;
                if (r0 < m_dim) y[static_cast<ulong>(r0) * static_cast<ulong>(n_dim) + cc] = f32_to_bf16(v00 + bv0);
                if (r1 < m_dim) y[static_cast<ulong>(r1) * static_cast<ulong>(n_dim) + cc] = f32_to_bf16(v10 + bv0);
            }
        }
    }
#else
    (void)x; (void)wq; (void)scales; (void)zeros; (void)bias; (void)y;
    (void)m_dim; (void)k_dim; (void)n_dim; (void)group_size; (void)has_bias;
#endif
}

// ---------------------------------------------------------------------------
// 4b-bis. MLX Affine Q4 Prefill Tensor Core GEMM (M >= 64, N >= 64, BK = 64):
//         64x128x64 tile, 8 warps = 256 threads, 2-stage cp.async (48 KiB SMEM) with
//         software-pipelined weight prefetch (`pk_next = __ldg(...)` issued BEFORE all 16
//         Tensor Core MMAs, dequantized cooperatively ONCE across all 256 threads AFTER MMA —
//         zero redundant dequant across M-warps + 100% HBM latency overlap + 8-group uint4
//         scale/zero register cache + native SM90+/SM120a `bf16x2` dequant!).
//         Grid: (ceil(N / 128), ceil(M / 64), 1), Block: (256, 1, 1).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void qmm_nax_4b_k64_impl(
    const bf16_t* x,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint group_size,
    uint has_bias,
    uint3 tgid
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint BM = 64u;
    constexpr uint BN = 128u;
    constexpr uint BK = 64u;

    const uint num_m = (m_dim + BM - 1u) / BM;
    const uint num_n = (n_dim + BN - 1u) / BN;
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
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint num_groups = k_dim / group_size;
    const uint packed_cols = k_dim >> 1;
    const bool fast_group = (group_size >= 32u) && ((group_size & (group_size - 1u)) == 0u)
        && ((k_dim & 31u) == 0u)
        && ((reinterpret_cast<size_t>(wq) & 15u) == 0u);
    const uint gs_shift = fast_group ? static_cast<uint>(__ffs(static_cast<int>(group_size)) - 1) : 0u;
    const bool x_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(x) & 15u) == 0u);

    __shared__ uint4 sA[2][2][BM * 4u];
    __shared__ uint4 sB[2][2][BN * 4u];

    const uint warp_m_row = (sgitg >> 2) * 32u;
    const uint warp_n_row = (sgitg & 3u) * 32u;
    float c[2][4][4] = {{{0.f}}};

    const uint num_k = (k_dim + BK - 1u) / BK;
    if (num_k == 0u) return;

    // A[64, 64]: 256 threads load 512 uint4 -> 2 uint4/thread (r0=0..31, r1=32..63, c8=0..7).
    const uint ar = tid >> 3;
    const uint ac8 = tid & 7u;
    const uint a_kh = ac8 >> 2;
    const uint a_c4 = ac8 & 3u;
    const uint a_off = ac8 << 3;
    const uint gr_a0 = row0 + ar;
    const uint gr_a1 = row0 + ar + 32u;
    const bool a0_ok = (gr_a0 < m_dim);
    const bool a1_ok = (gr_a1 < m_dim);
    const bf16_t* x_row0 = x + static_cast<ulong>(a0_ok ? gr_a0 : 0u) * static_cast<ulong>(k_dim);
    const bf16_t* x_row1 = x + static_cast<ulong>(a1_ok ? gr_a1 : 0u) * static_cast<ulong>(k_dim);
    const uint sw_a0 = tensa_bf16_detail::swizzle_c4(ar, a_c4);
    const uint sw_a1 = tensa_bf16_detail::swizzle_c4(ar + 32u, a_c4);

    // B[128, 64]: 256 threads load 128 rows x 2 uint4 (2 threads/row x 16B = 32B FULL SECTOR!).
    const uint br = tid >> 1;
    const uint b_kh = tid & 1u;
    const uint b_off = b_kh << 5;
    const uint gc_b = col0 + br;
    const bool b_ok = (gc_b < n_dim);
    const uchar* w_row = b_ok ? (wq + static_cast<ulong>(gc_b) * static_cast<ulong>(packed_cols)) : nullptr;
    const bf16_t* s_row = b_ok ? (scales + static_cast<ulong>(gc_b) * static_cast<ulong>(num_groups)) : nullptr;
    const bf16_t* z_row = b_ok ? (zeros + static_cast<ulong>(gc_b) * static_cast<ulong>(num_groups)) : nullptr;
    const uint sw_b0 = tensa_bf16_detail::swizzle_c4(br, 0u);
    const uint sw_b1 = tensa_bf16_detail::swizzle_c4(br, 1u);
    const uint sw_b2 = tensa_bf16_detail::swizzle_c4(br, 2u);
    const uint sw_b3 = tensa_bf16_detail::swizzle_c4(br, 3u);

    auto dequant_u32_to_u4 = [](uint p, tensa_bf16_detail::Q4DequantScale dq) -> uint4 {
        return make_uint4(
            tensa_bf16_detail::dequant_q4_byte_to_bf16x2(p & 0xFFu, dq),
            tensa_bf16_detail::dequant_q4_byte_to_bf16x2((p >> 8) & 0xFFu, dq),
            tensa_bf16_detail::dequant_q4_byte_to_bf16x2((p >> 16) & 0xFFu, dq),
            tensa_bf16_detail::dequant_q4_byte_to_bf16x2((p >> 24) & 0xFFu, dq)
        );
    };

    uint4 sc_cache = make_uint4(0u, 0u, 0u, 0u);
    uint4 zr_cache = make_uint4(0u, 0u, 0u, 0u);
    uint sz_reg_base = 0xFFFFFFFFu;
    const bool use_sz_reg = b_ok && fast_group && (group_size >= 64u);

    auto fetch_sz_u4 = [&](const bf16_t* row, uint g_base) -> uint4 {
        if ((g_base + 8u <= num_groups) && ((reinterpret_cast<size_t>(row + g_base) & 15u) == 0u)) {
            return __ldg(reinterpret_cast<const uint4*>(row + g_base));
        }
        auto load_pair = [&](uint off) -> uint {
            const uint lo = (g_base + off < num_groups) ? static_cast<uint>(__ldg(row + g_base + off)) : 0u;
            const uint hi = (g_base + off + 1u < num_groups) ? static_cast<uint>(__ldg(row + g_base + off + 1u)) : 0u;
            return lo | (hi << 16);
        };
        return make_uint4(load_pair(0u), load_pair(2u), load_pair(4u), load_pair(6u));
    };

    auto pick_u16_u4 = [](const uint4& v, uint idx) -> ushort {
        const uint w = (idx & 4u)
            ? ((idx & 2u) ? v.w : v.z)
            : ((idx & 2u) ? v.y : v.x);
        return static_cast<ushort>((idx & 1u) ? (w >> 16) : (w & 0xFFFFu));
    };

    auto issue_a_and_prefetch_b = [&](uint kt, uint st, uint4& pk_out) {
        const uint k0 = kt * BK;
        const bool ka_ok = (k0 + a_off < k_dim);
        if (x_vec) {
            const uint safe_kc = ka_ok ? (k0 + a_off) : 0u;
            tensa_cp_async_16_z(sA[st][a_kh] + sw_a0, x_row0 + safe_kc, a0_ok && ka_ok);
            tensa_cp_async_16_z(sA[st][a_kh] + sw_a1, x_row1 + safe_kc, a1_ok && ka_ok);
        } else {
            tensa_bf16_detail::load_bf16_row_scalar_to_u4(sA[st][a_kh] + sw_a0, x_row0, k0 + a_off, k_dim, a0_ok);
            tensa_bf16_detail::load_bf16_row_scalar_to_u4(sA[st][a_kh] + sw_a1, x_row1, k0 + a_off, k_dim, a1_ok);
        }
        const uint gk = k0 + b_off;
        if (b_ok && fast_group && (gk + 32u <= k_dim)) {
            pk_out = __ldg(reinterpret_cast<const uint4*>(w_row + (gk >> 1)));
        }
    };

    auto dequant_store_b = [&](uint kt, uint st, const uint4& pk) {
        const uint gk = kt * BK + b_off;
        if (b_ok && fast_group && (gk + 32u <= k_dim)) {
            const uint g = gk >> gs_shift;
            ushort sc_bits, zr_bits;
            if (use_sz_reg) {
                const uint g_base = g & ~7u;
                if (g_base != sz_reg_base) {
                    sc_cache = fetch_sz_u4(s_row, g_base);
                    zr_cache = fetch_sz_u4(z_row, g_base);
                    sz_reg_base = g_base;
                }
                sc_bits = pick_u16_u4(sc_cache, g & 7u);
                zr_bits = pick_u16_u4(zr_cache, g & 7u);
            } else {
                sc_bits = __ldg(s_row + g);
                zr_bits = __ldg(z_row + g);
            }
            const tensa_bf16_detail::Q4DequantScale dq =
                tensa_bf16_detail::make_q4_dequant_scale(sc_bits, zr_bits);
            sB[st][b_kh][sw_b0] = dequant_u32_to_u4(pk.x, dq);
            sB[st][b_kh][sw_b1] = dequant_u32_to_u4(pk.y, dq);
            sB[st][b_kh][sw_b2] = dequant_u32_to_u4(pk.z, dq);
            sB[st][b_kh][sw_b3] = dequant_u32_to_u4(pk.w, dq);
        } else if (b_ok) {
            sB[st][b_kh][sw_b0] = tensa_bf16_detail::dequant_8_to_bf16_u4<4>(w_row, s_row, z_row, gk, k_dim, group_size, gs_shift, false);
            sB[st][b_kh][sw_b1] = tensa_bf16_detail::dequant_8_to_bf16_u4<4>(w_row, s_row, z_row, gk + 8u, k_dim, group_size, gs_shift, false);
            sB[st][b_kh][sw_b2] = tensa_bf16_detail::dequant_8_to_bf16_u4<4>(w_row, s_row, z_row, gk + 16u, k_dim, group_size, gs_shift, false);
            sB[st][b_kh][sw_b3] = tensa_bf16_detail::dequant_8_to_bf16_u4<4>(w_row, s_row, z_row, gk + 24u, k_dim, group_size, gs_shift, false);
        } else {
            sB[st][b_kh][sw_b0] = make_uint4(0u, 0u, 0u, 0u);
            sB[st][b_kh][sw_b1] = make_uint4(0u, 0u, 0u, 0u);
            sB[st][b_kh][sw_b2] = make_uint4(0u, 0u, 0u, 0u);
            sB[st][b_kh][sw_b3] = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    uint4 pk0 = make_uint4(0u, 0u, 0u, 0u);
    issue_a_and_prefetch_b(0u, 0u, pk0);
    tensa_cp_async_commit();
    dequant_store_b(0u, 0u, pk0);
    tensa_cp_async_wait<0>();
    __syncthreads();

    uint cur = 0u;
    for (uint kt = 0u; kt < num_k; ++kt) {
        const uint nxt = cur ^ 1u;
        uint4 pk_next = make_uint4(0u, 0u, 0u, 0u);
        if (kt + 1u < num_k) {
            // Issue non-blocking A cp.async + B __ldg prefetch BEFORE all 16 MMAs so HBM
            // latency overlaps 100% with Tensor Core execution!
            issue_a_and_prefetch_b(kt + 1u, nxt, pk_next);
            tensa_cp_async_commit();
        }
        tensa_bf16_detail::mma_warp_k32<2>(sA[cur][0], sB[cur][0], warp_m_row, warp_n_row, lane, c);
        tensa_bf16_detail::mma_warp_k32<2>(sA[cur][1], sB[cur][1], warp_m_row, warp_n_row, lane, c);
        if (kt + 1u < num_k) {
            dequant_store_b(kt + 1u, nxt, pk_next);
            tensa_cp_async_wait<0>();
            __syncthreads();
        }
        cur = nxt;
    }

    tensa_bf16_detail::store_warp_mma_bf16<2>(
        y, bias, row0, col0, warp_m_row, warp_n_row, m_dim, n_dim, has_bias, lane, c
    );
#else
    qmm_small_impl<4>(x, wq, scales, zeros, bias, y, m_dim, k_dim, n_dim, group_size, has_bias, tgid);
#endif
}

// ---------------------------------------------------------------------------
// 4b. MLX Affine Q8 / Q4 Tensor Core GEMM (M >= 64, N >= 64): 128x128x32, 8 warps = 256 threads,
//     3-stage cp.async pipeline (single __syncthreads()) + CTA L2 swizzling + vectorized dequant
//     + ldmatrix.x4 (64x32/warp = 4x4 MMAs, 48 KiB SMEM).
//     Grid: (ceil(N / 128), ceil(M / 128), 1), Block: (256, 1, 1).
// ---------------------------------------------------------------------------

template <int BITS>
__device__ __forceinline__ void qmm_nax_impl(
    const bf16_t* x,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint group_size,
    uint has_bias,
    uint3 tgid
) {
    constexpr uint BM = 128u;
    constexpr uint BN = 128u;
    constexpr uint BK = 32u;

    const uint num_m = (m_dim + BM - 1u) / BM;
    const uint num_n = (n_dim + BN - 1u) / BN;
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
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint num_groups = k_dim / group_size;
    const uint packed_cols = (BITS == 4) ? (k_dim >> 1) : k_dim;
    const bool fast_group = (group_size >= 8u) && ((group_size & (group_size - 1u)) == 0u)
        && ((k_dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(wq) & ((BITS == 8) ? 7u : 3u)) == 0u);
    const uint gs_shift = fast_group ? static_cast<uint>(__ffs(static_cast<int>(group_size)) - 1) : 0u;
    const bool x_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(x) & 15u) == 0u);

    const uint r_load = tid >> 2;  // 0..63
    const uint c4 = tid & 3u;      // 0..3
    const uint c_off = c4 << 3;    // 0, 8, 16, 24

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint4 sA[3][BM * 4u];
    __shared__ uint4 sB[3][BN * 4u];

    const uint warp_m_row = (sgitg >> 2) * 64u;
    const uint warp_n_row = (sgitg & 3u) * 32u;
    float c[4][4][4] = {{{0.f}}};

    const uint num_k = (k_dim + BK - 1u) / BK;
    if (num_k == 0u) return;

    const uint gr_a0 = row0 + r_load;
    const uint gr_a1 = row0 + r_load + 64u;
    const uint gc_b0 = col0 + r_load;
    const uint gc_b1 = col0 + r_load + 64u;
    const bf16_t* x_row0 = x + static_cast<ulong>(min(gr_a0, m_dim - 1u)) * static_cast<ulong>(k_dim);
    const bf16_t* x_row1 = x + static_cast<ulong>(min(gr_a1, m_dim - 1u)) * static_cast<ulong>(k_dim);
    const uchar* w_row0 = (gc_b0 < n_dim) ? (wq + static_cast<ulong>(gc_b0) * static_cast<ulong>(packed_cols)) : nullptr;
    const uchar* w_row1 = (gc_b1 < n_dim) ? (wq + static_cast<ulong>(gc_b1) * static_cast<ulong>(packed_cols)) : nullptr;
    const bf16_t* s_row0 = (gc_b0 < n_dim) ? (scales + static_cast<ulong>(gc_b0) * static_cast<ulong>(num_groups)) : nullptr;
    const bf16_t* s_row1 = (gc_b1 < n_dim) ? (scales + static_cast<ulong>(gc_b1) * static_cast<ulong>(num_groups)) : nullptr;
    const bf16_t* z_row0 = (gc_b0 < n_dim) ? (zeros + static_cast<ulong>(gc_b0) * static_cast<ulong>(num_groups)) : nullptr;
    const bf16_t* z_row1 = (gc_b1 < n_dim) ? (zeros + static_cast<ulong>(gc_b1) * static_cast<ulong>(num_groups)) : nullptr;
    const uint sw_0 = tensa_bf16_detail::swizzle_c4(r_load, c4);
    const uint sw_1 = tensa_bf16_detail::swizzle_c4(r_load + 64u, c4);
    const bool a0_ok = (gr_a0 < m_dim);
    const bool a1_ok = (gr_a1 < m_dim);

    auto load_stage = [&](uint kt, uint st) {
        const uint k0 = kt * BK;
        const bool k_ok = (k0 + c_off < k_dim);
        const uint safe_kc = k_ok ? (k0 + c_off) : 0u;
        if (x_vec) {
            tensa_cp_async_16_z(sA[st] + sw_0, x_row0 + safe_kc, a0_ok && k_ok);
            tensa_cp_async_16_z(sA[st] + sw_1, x_row1 + safe_kc, a1_ok && k_ok);
        } else {
            tensa_bf16_detail::load_bf16_row_scalar_to_u4(sA[st] + sw_0, x_row0, k0 + c_off, k_dim, a0_ok);
            tensa_bf16_detail::load_bf16_row_scalar_to_u4(sA[st] + sw_1, x_row1, k0 + c_off, k_dim, a1_ok);
        }

        sB[st][sw_0] = (gc_b0 < n_dim)
            ? tensa_bf16_detail::dequant_8_to_bf16_u4<BITS>(
                w_row0, s_row0, z_row0, k0 + c_off, k_dim, group_size, gs_shift, fast_group)
            : make_uint4(0u, 0u, 0u, 0u);
        sB[st][sw_1] = (gc_b1 < n_dim)
            ? tensa_bf16_detail::dequant_8_to_bf16_u4<BITS>(
                w_row1, s_row1, z_row1, k0 + c_off, k_dim, group_size, gs_shift, fast_group)
            : make_uint4(0u, 0u, 0u, 0u);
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

        tensa_bf16_detail::mma_warp_k32<4>(sA[st], sB[st], warp_m_row, warp_n_row, lane, c);

        tensa_cp_async_wait<1>();
        __syncthreads();
        st = (st == 2u) ? 0u : (st + 1u);
    }

    tensa_bf16_detail::store_warp_mma_bf16<4>(
        y, bias, row0, col0, warp_m_row, warp_n_row, m_dim, n_dim, has_bias, lane, c
    );
#else
    qmm_small_impl<BITS>(x, wq, scales, zeros, bias, y, m_dim, k_dim, n_dim, group_size, has_bias, tgid);
#endif
}

TENSA_KERNEL_BOUNDS(128, 4) qmm_affine_5b(
    TENSA_GRID_PARAM,
    const bf16_t* x, const uchar* wq, const bf16_t* scales, const bf16_t* zeros,
    const bf16_t* bias, bf16_t* y,
    uint m_dim, uint k_dim, uint n_dim, uint group_size, uint has_bias, uint out_stride
) {
    qmm_small_impl<5>(x, wq, scales, zeros, bias, y, m_dim, k_dim, n_dim, group_size, has_bias, threadgroup_position_in_grid(), out_stride);
}

TENSA_KERNEL_BOUNDS(128, 4) qmm_affine_6b(
    TENSA_GRID_PARAM,
    const bf16_t* x, const uchar* wq, const bf16_t* scales, const bf16_t* zeros,
    const bf16_t* bias, bf16_t* y,
    uint m_dim, uint k_dim, uint n_dim, uint group_size, uint has_bias, uint out_stride
) {
    qmm_small_impl<6>(x, wq, scales, zeros, bias, y, m_dim, k_dim, n_dim, group_size, has_bias, threadgroup_position_in_grid(), out_stride);
}

TENSA_KERNEL_BOUNDS(128, 4) qmm_affine_8b(
    TENSA_GRID_PARAM,
    const bf16_t* x, const uchar* wq, const bf16_t* scales, const bf16_t* zeros,
    const bf16_t* bias, bf16_t* y,
    uint m_dim, uint k_dim, uint n_dim, uint group_size, uint has_bias, uint out_stride
) {
    qmm_small_impl<8>(x, wq, scales, zeros, bias, y, m_dim, k_dim, n_dim, group_size, has_bias, threadgroup_position_in_grid(), out_stride);
}

TENSA_KERNEL_BOUNDS(256, 2) qmm_nax_8b(
    TENSA_GRID_PARAM,
    const bf16_t* x, const uchar* wq, const bf16_t* scales, const bf16_t* zeros,
    const bf16_t* bias, bf16_t* y,
    uint m_dim, uint k_dim, uint n_dim, uint group_size, uint has_bias
) {
    qmm_nax_impl<8>(x, wq, scales, zeros, bias, y, m_dim, k_dim, n_dim, group_size, has_bias, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 4) qmm_affine_4b(
    TENSA_GRID_PARAM,
    const bf16_t* x, const uchar* wq, const bf16_t* scales, const bf16_t* zeros,
    const bf16_t* bias, bf16_t* y,
    uint m_dim, uint k_dim, uint n_dim, uint group_size, uint has_bias, uint out_stride
) {
    qmm_small_impl<4>(x, wq, scales, zeros, bias, y, m_dim, k_dim, n_dim, group_size, has_bias, threadgroup_position_in_grid(), out_stride);
}

TENSA_KERNEL_BOUNDS(256, 2) qmm_nax_4b(
    TENSA_GRID_PARAM,
    const bf16_t* x, const uchar* wq, const bf16_t* scales, const bf16_t* zeros,
    const bf16_t* bias, bf16_t* y,
    uint m_dim, uint k_dim, uint n_dim, uint group_size, uint has_bias
) {
    qmm_nax_4b_k64_impl(x, wq, scales, zeros, bias, y, m_dim, k_dim, n_dim, group_size, has_bias, threadgroup_position_in_grid());
}

// ---------------------------------------------------------------------------
// 5. Embeddings, Vectorized RMSNorm, SwiGLU, SiLU, AddScaled, Cast
// ---------------------------------------------------------------------------

TENSA_KERNEL embed_lookup_bf16(
    TENSA_GRID_PARAM,
    const int* ids,
    const bf16_t* table,
    bf16_t* out,
    uint seq_len,
    uint embed_dim,
    uint vocab_size,
    float scale
) {
    const uint3 gid = thread_position_in_grid();
    const uint col = gid.x;
    const uint row = gid.y;
    if (row >= seq_len || col >= embed_dim) return;
    int raw_id = ids[row];
    uint id = (raw_id >= 0 && static_cast<uint>(raw_id) < vocab_size) ? static_cast<uint>(raw_id) : 0u;
    float v = bf16_to_f32(table[static_cast<ulong>(id) * embed_dim + col]) * scale;
    out[static_cast<ulong>(row) * embed_dim + col] = f32_to_bf16(v);
}

TENSA_KERNEL embed_lookup_q8(
    TENSA_GRID_PARAM,
    const int* ids,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    bf16_t* out,
    uint seq_len,
    uint embed_dim,
    uint vocab_size,
    uint group_size,
    float scale
) {
    const uint3 gid = thread_position_in_grid();
    const uint col = gid.x;
    const uint row = gid.y;
    if (row >= seq_len || col >= embed_dim) return;
    int raw_id = ids[row];
    uint id = (raw_id >= 0 && static_cast<uint>(raw_id) < vocab_size) ? static_cast<uint>(raw_id) : 0u;
    uint num_groups = embed_dim / group_size;
    uint g = col / group_size;
    float sc = bf16_to_f32(scales[static_cast<ulong>(id) * num_groups + g]);
    float zr = bf16_to_f32(zeros[static_cast<ulong>(id) * num_groups + g]);
    uchar q = wq[static_cast<ulong>(id) * embed_dim + col];
    out[static_cast<ulong>(row) * embed_dim + col] = f32_to_bf16(fmaf(float(q), sc, zr) * scale);
}

TENSA_KERNEL embed_lookup_q4(
    TENSA_GRID_PARAM,
    const int* ids,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    bf16_t* out,
    uint seq_len,
    uint embed_dim,
    uint vocab_size,
    uint group_size,
    float scale
) {
    const uint3 gid = thread_position_in_grid();
    const uint col = gid.x;
    const uint row = gid.y;
    if (row >= seq_len || col >= embed_dim) return;
    int raw_id = ids[row];
    uint id = (raw_id >= 0 && static_cast<uint>(raw_id) < vocab_size) ? static_cast<uint>(raw_id) : 0u;
    uint num_groups = embed_dim / group_size;
    uint packed_cols = embed_dim >> 1;
    uint g = col / group_size;
    float sc = bf16_to_f32(scales[static_cast<ulong>(id) * num_groups + g]);
    float zr = bf16_to_f32(zeros[static_cast<ulong>(id) * num_groups + g]);
    uchar bv = wq[static_cast<ulong>(id) * packed_cols + (col >> 1)];
    uint q = ((col & 1u) == 0u) ? static_cast<uint>(bv & 0xFu) : static_cast<uint>(bv >> 4);
    out[static_cast<ulong>(row) * embed_dim + col] = f32_to_bf16(fmaf(float(q), sc, zr) * scale);
}

TENSA_KERNEL_BOUNDS(256, 4) rmsnorm_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* weight,
    bf16_t* y,
    uint d_dim,
    float eps
) {
    __shared__ float partial[32];
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint tg_size = blockDim.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;

    const bf16_t* xr = x + static_cast<ulong>(row) * static_cast<ulong>(d_dim);
    bf16_t* yr = y + static_cast<ulong>(row) * static_cast<ulong>(d_dim);

    const bool vec8 = ((d_dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(xr) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(weight) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(yr) & 15u) == 0u);

    float sum_sq = 0.0f;
    if (vec8) {
        const uint d8 = d_dim >> 3;
        const uint4* xv4 = reinterpret_cast<const uint4*>(xr);
        for (uint i = tid; i < d8; i += tg_size) {
            uint4 v = __ldg(xv4 + i);
            float f0 = bf16_to_f32(v.x & 0xffffu), f1 = bf16_to_f32(v.x >> 16);
            float f2 = bf16_to_f32(v.y & 0xffffu), f3 = bf16_to_f32(v.y >> 16);
            float f4 = bf16_to_f32(v.z & 0xffffu), f5 = bf16_to_f32(v.z >> 16);
            float f6 = bf16_to_f32(v.w & 0xffffu), f7 = bf16_to_f32(v.w >> 16);
            sum_sq = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, fmaf(f3, f3,
                     fmaf(f4, f4, fmaf(f5, f5, fmaf(f6, f6, fmaf(f7, f7, sum_sq))))))));
        }
    } else {
        for (uint i = tid; i < d_dim; i += tg_size) {
            float v = bf16_to_f32(__ldg(xr + i));
            sum_sq = fmaf(v, v, sum_sq);
        }
    }

    sum_sq = simd_sum(sum_sq);
    if (lane == 0u) partial[sg] = sum_sq;
    __syncthreads();

    const uint num_sg = (tg_size + 31u) >> 5;
    if (tid == 0u) {
        float total = 0.0f;
        for (uint s = 0u; s < num_sg; ++s) total += partial[s];
        partial[0] = rsqrtf(total / float(d_dim) + eps);
    }
    __syncthreads();
    const float inv_rms = partial[0];

    if (vec8) {
        const uint d8 = d_dim >> 3;
        const uint4* xv4 = reinterpret_cast<const uint4*>(xr);
        const uint4* wv4 = reinterpret_cast<const uint4*>(weight);
        uint4* yv4 = reinterpret_cast<uint4*>(yr);
        for (uint i = tid; i < d8; i += tg_size) {
            uint4 xv = __ldg(xv4 + i);
            uint4 wv = __ldg(wv4 + i);
            yv4[i] = make_uint4(
                tensa_bf16_detail::pack_f32x2_bf16(
                    bf16_to_f32(wv.x & 0xffffu) * (bf16_to_f32(xv.x & 0xffffu) * inv_rms),
                    bf16_to_f32(wv.x >> 16)     * (bf16_to_f32(xv.x >> 16)     * inv_rms)
                ),
                tensa_bf16_detail::pack_f32x2_bf16(
                    bf16_to_f32(wv.y & 0xffffu) * (bf16_to_f32(xv.y & 0xffffu) * inv_rms),
                    bf16_to_f32(wv.y >> 16)     * (bf16_to_f32(xv.y >> 16)     * inv_rms)
                ),
                tensa_bf16_detail::pack_f32x2_bf16(
                    bf16_to_f32(wv.z & 0xffffu) * (bf16_to_f32(xv.z & 0xffffu) * inv_rms),
                    bf16_to_f32(wv.z >> 16)     * (bf16_to_f32(xv.z >> 16)     * inv_rms)
                ),
                tensa_bf16_detail::pack_f32x2_bf16(
                    bf16_to_f32(wv.w & 0xffffu) * (bf16_to_f32(xv.w & 0xffffu) * inv_rms),
                    bf16_to_f32(wv.w >> 16)     * (bf16_to_f32(xv.w >> 16)     * inv_rms)
                )
            );
        }
    } else {
        for (uint i = tid; i < d_dim; i += tg_size) {
            yr[i] = f32_to_bf16(bf16_to_f32(__ldg(weight + i)) * (bf16_to_f32(__ldg(xr + i)) * inv_rms));
        }
    }
}

TENSA_KERNEL_BOUNDS(256, 4) add_rmsnorm_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    const bf16_t* __restrict__ weight,
    bf16_t* res_out,
    bf16_t* __restrict__ norm_out,
    float scale,
    uint d_dim,
    float eps
) {
    __shared__ float partial[32];
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint tg_size = blockDim.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;

    const ulong base = static_cast<ulong>(row) * static_cast<ulong>(d_dim);
    const bf16_t* ar = a + base;
    const bf16_t* br = b + base;
    bf16_t* rr = res_out + base;
    bf16_t* nr = norm_out + base;

    const bool vec8 = ((d_dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(ar) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(br) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(weight) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(rr) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(nr) & 15u) == 0u);

    const uint d8 = d_dim >> 3;
    float sum_sq = 0.0f;

    // Single-pass register-cached 128-bit `uint4` fast path for `d_dim <= 2048` (zero re-read of `rr`!).
    if (vec8 && d8 <= tg_size) {
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
        if (tid < d8) {
            const uint4 av = __ldg(reinterpret_cast<const uint4*>(ar) + tid);
            const uint4 bv = __ldg(reinterpret_cast<const uint4*>(br) + tid);
            v0 = fmaf(scale, bf16_to_f32(bv.x & 0xffffu), bf16_to_f32(av.x & 0xffffu));
            v1 = fmaf(scale, bf16_to_f32(bv.x >> 16),     bf16_to_f32(av.x >> 16));
            v2 = fmaf(scale, bf16_to_f32(bv.y & 0xffffu), bf16_to_f32(av.y & 0xffffu));
            v3 = fmaf(scale, bf16_to_f32(bv.y >> 16),     bf16_to_f32(av.y >> 16));
            v4 = fmaf(scale, bf16_to_f32(bv.z & 0xffffu), bf16_to_f32(av.z & 0xffffu));
            v5 = fmaf(scale, bf16_to_f32(bv.z >> 16),     bf16_to_f32(av.z >> 16));
            v6 = fmaf(scale, bf16_to_f32(bv.w & 0xffffu), bf16_to_f32(av.w & 0xffffu));
            v7 = fmaf(scale, bf16_to_f32(bv.w >> 16),     bf16_to_f32(av.w >> 16));
            sum_sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3,
                     fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, v7 * v7)))))));
            reinterpret_cast<uint4*>(rr)[tid] = make_uint4(
                tensa_bf16_detail::pack_f32x2_bf16(v0, v1),
                tensa_bf16_detail::pack_f32x2_bf16(v2, v3),
                tensa_bf16_detail::pack_f32x2_bf16(v4, v5),
                tensa_bf16_detail::pack_f32x2_bf16(v6, v7)
            );
        }
        sum_sq = simd_sum(sum_sq);
        if (lane == 0u) partial[sg] = sum_sq;
        __syncthreads();
        const uint num_sg = (tg_size + 31u) >> 5;
        if (sg == 0u) {
            float tot = simd_sum((lane < num_sg) ? partial[lane] : 0.0f);
            if (lane == 0u) partial[0] = rsqrtf(tot / float(d_dim) + eps);
        }
        __syncthreads();
        const float inv_rms = partial[0];
        if (tid < d8) {
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(weight) + tid);
            reinterpret_cast<uint4*>(nr)[tid] = make_uint4(
                tensa_bf16_detail::pack_f32x2_bf16(bf16_to_f32(wv.x & 0xffffu) * (v0 * inv_rms), bf16_to_f32(wv.x >> 16) * (v1 * inv_rms)),
                tensa_bf16_detail::pack_f32x2_bf16(bf16_to_f32(wv.y & 0xffffu) * (v2 * inv_rms), bf16_to_f32(wv.y >> 16) * (v3 * inv_rms)),
                tensa_bf16_detail::pack_f32x2_bf16(bf16_to_f32(wv.z & 0xffffu) * (v4 * inv_rms), bf16_to_f32(wv.z >> 16) * (v5 * inv_rms)),
                tensa_bf16_detail::pack_f32x2_bf16(bf16_to_f32(wv.w & 0xffffu) * (v6 * inv_rms), bf16_to_f32(wv.w >> 16) * (v7 * inv_rms))
            );
        }
        return;
    }

    if (vec8) {
        const uint4* av4 = reinterpret_cast<const uint4*>(ar);
        const uint4* bv4 = reinterpret_cast<const uint4*>(br);
        uint4* rv4 = reinterpret_cast<uint4*>(rr);
        for (uint i = tid; i < d8; i += tg_size) {
            const uint4 av = __ldg(av4 + i);
            const uint4 bv = __ldg(bv4 + i);
            const float v0 = fmaf(scale, bf16_to_f32(bv.x & 0xffffu), bf16_to_f32(av.x & 0xffffu));
            const float v1 = fmaf(scale, bf16_to_f32(bv.x >> 16),     bf16_to_f32(av.x >> 16));
            const float v2 = fmaf(scale, bf16_to_f32(bv.y & 0xffffu), bf16_to_f32(av.y & 0xffffu));
            const float v3 = fmaf(scale, bf16_to_f32(bv.y >> 16),     bf16_to_f32(av.y >> 16));
            const float v4 = fmaf(scale, bf16_to_f32(bv.z & 0xffffu), bf16_to_f32(av.z & 0xffffu));
            const float v5 = fmaf(scale, bf16_to_f32(bv.z >> 16),     bf16_to_f32(av.z >> 16));
            const float v6 = fmaf(scale, bf16_to_f32(bv.w & 0xffffu), bf16_to_f32(av.w & 0xffffu));
            const float v7 = fmaf(scale, bf16_to_f32(bv.w >> 16),     bf16_to_f32(av.w >> 16));
            sum_sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3,
                     fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, fmaf(v7, v7, sum_sq))))))));
            rv4[i] = make_uint4(
                tensa_bf16_detail::pack_f32x2_bf16(v0, v1),
                tensa_bf16_detail::pack_f32x2_bf16(v2, v3),
                tensa_bf16_detail::pack_f32x2_bf16(v4, v5),
                tensa_bf16_detail::pack_f32x2_bf16(v6, v7)
            );
        }
    } else {
        for (uint i = tid; i < d_dim; i += tg_size) {
            float v = fmaf(scale, bf16_to_f32(__ldg(br + i)), bf16_to_f32(__ldg(ar + i)));
            rr[i] = f32_to_bf16(v);
            sum_sq = fmaf(v, v, sum_sq);
        }
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0u) partial[sg] = sum_sq;
    __syncthreads();

    const uint num_sg = (tg_size + 31u) >> 5;
    if (sg == 0u) {
        float total = simd_sum((lane < num_sg) ? partial[lane] : 0.0f);
        if (lane == 0u) partial[0] = rsqrtf(total / float(d_dim) + eps);
    }
    __syncthreads();
    const float inv_rms = partial[0];

    if (vec8) {
        const uint4* rv4 = reinterpret_cast<const uint4*>(rr);
        const uint4* wv4 = reinterpret_cast<const uint4*>(weight);
        uint4* nv4 = reinterpret_cast<uint4*>(nr);
        for (uint i = tid; i < d8; i += tg_size) {
            const uint4 rv = __ldg(rv4 + i);
            const uint4 wv = __ldg(wv4 + i);
            nv4[i] = make_uint4(
                tensa_bf16_detail::pack_f32x2_bf16(bf16_to_f32(wv.x & 0xffffu) * (bf16_to_f32(rv.x & 0xffffu) * inv_rms), bf16_to_f32(wv.x >> 16) * (bf16_to_f32(rv.x >> 16) * inv_rms)),
                tensa_bf16_detail::pack_f32x2_bf16(bf16_to_f32(wv.y & 0xffffu) * (bf16_to_f32(rv.y & 0xffffu) * inv_rms), bf16_to_f32(wv.y >> 16) * (bf16_to_f32(rv.y >> 16) * inv_rms)),
                tensa_bf16_detail::pack_f32x2_bf16(bf16_to_f32(wv.z & 0xffffu) * (bf16_to_f32(rv.z & 0xffffu) * inv_rms), bf16_to_f32(wv.z >> 16) * (bf16_to_f32(rv.z >> 16) * inv_rms)),
                tensa_bf16_detail::pack_f32x2_bf16(bf16_to_f32(wv.w & 0xffffu) * (bf16_to_f32(rv.w & 0xffffu) * inv_rms), bf16_to_f32(wv.w >> 16) * (bf16_to_f32(rv.w >> 16) * inv_rms))
            );
        }
    } else {
        for (uint i = tid; i < d_dim; i += tg_size) {
            nr[i] = f32_to_bf16(bf16_to_f32(__ldg(weight + i)) * (bf16_to_f32(rr[i]) * inv_rms));
        }
    }
}

// Fused scaled residual add + RMSNorm + NVFP4 dynamic per-row quantization (`d_dim <= 4096 &&
// (d_dim & 63) == 0`, 256 threads/row): writes BF16 `res_out`, BF16 `norm_out`, AND SM120a
// pre-quantized `(OutPk, OutSf, OutRowScale)` directly from SMEM with zero HBM re-reads,
// eliminating downstream `nvfp4_quant_rows_bf16` launches and full-GPU barriers.
// Guarded at kernel declaration level so non-SM120a PTX never exports an empty no-op stub.
#if defined(TENSA_CUDA_SM120A) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
TENSA_KERNEL_BOUNDS(256, 2) add_rmsnorm_fp4_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    const bf16_t* weight,
    bf16_t* res_out,
    bf16_t* norm_out,
    uchar* out_pk,
    uchar* out_sf,
    float* out_row_scale,
    float scale,
    uint d_dim,
    float eps
) {
    __shared__ float partial[8];
    __shared__ uint4 s_norm4[512];  // 4096 BF16 = 8 KiB, 16B-aligned
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint d8 = d_dim >> 3;

    const ulong base = static_cast<ulong>(row) * static_cast<ulong>(d_dim);
    const uint4* a4 = reinterpret_cast<const uint4*>(a + base);
    const uint4* b4 = reinterpret_cast<const uint4*>(b + base);
    const uint4* w4 = reinterpret_cast<const uint4*>(weight);
    uint4* r4 = reinterpret_cast<uint4*>(res_out + base);
    uint4* n4 = reinterpret_cast<uint4*>(norm_out + base);

    float sum_sq = 0.0f;
    uint4 rv_cache[2];
#pragma unroll
    for (uint it = 0u; it < 2u; ++it) {
        const uint i = tid + (it << 8);
        if (i < d8) {
            const uint4 av = __ldg(a4 + i);
            const uint4 bv = __ldg(b4 + i);
            const float v0 = fmaf(scale, bf16_to_f32(bv.x & 0xffffu), bf16_to_f32(av.x & 0xffffu));
            const float v1 = fmaf(scale, bf16_to_f32(bv.x >> 16),     bf16_to_f32(av.x >> 16));
            const float v2 = fmaf(scale, bf16_to_f32(bv.y & 0xffffu), bf16_to_f32(av.y & 0xffffu));
            const float v3 = fmaf(scale, bf16_to_f32(bv.y >> 16),     bf16_to_f32(av.y >> 16));
            const float v4 = fmaf(scale, bf16_to_f32(bv.z & 0xffffu), bf16_to_f32(av.z & 0xffffu));
            const float v5 = fmaf(scale, bf16_to_f32(bv.z >> 16),     bf16_to_f32(av.z >> 16));
            const float v6 = fmaf(scale, bf16_to_f32(bv.w & 0xffffu), bf16_to_f32(av.w & 0xffffu));
            const float v7 = fmaf(scale, bf16_to_f32(bv.w >> 16),     bf16_to_f32(av.w >> 16));
            const uint4 rp = make_uint4(
                tensa_f32x2_to_bf16x2(v0, v1),
                tensa_f32x2_to_bf16x2(v2, v3),
                tensa_f32x2_to_bf16x2(v4, v5),
                tensa_f32x2_to_bf16x2(v6, v7)
            );
            r4[i] = rp;
            rv_cache[it] = rp;
            sum_sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3,
                     fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, fmaf(v7, v7, sum_sq))))))));
        }
    }
    const float w_sum = simd_sum(sum_sq);
    if (lane == 0u) partial[sg] = w_sum;
    __syncthreads();
    const float tot_sq = (partial[0] + partial[1]) + (partial[2] + partial[3])
                       + (partial[4] + partial[5]) + (partial[6] + partial[7]);
    const float inv_rms = rsqrtf(tot_sq / static_cast<float>(d_dim) + eps);

    float local_amax = 0.0f;
#pragma unroll
    for (uint it = 0u; it < 2u; ++it) {
        const uint i = tid + (it << 8);
        if (i < d8) {
            const uint4 rv = rv_cache[it];
            const uint4 wv = __ldg(w4 + i);
            const float y0 = bf16_to_f32(wv.x & 0xffffu) * (bf16_to_f32(rv.x & 0xffffu) * inv_rms);
            const float y1 = bf16_to_f32(wv.x >> 16)     * (bf16_to_f32(rv.x >> 16)     * inv_rms);
            const float y2 = bf16_to_f32(wv.y & 0xffffu) * (bf16_to_f32(rv.y & 0xffffu) * inv_rms);
            const float y3 = bf16_to_f32(wv.y >> 16)     * (bf16_to_f32(rv.y >> 16)     * inv_rms);
            const float y4 = bf16_to_f32(wv.z & 0xffffu) * (bf16_to_f32(rv.z & 0xffffu) * inv_rms);
            const float y5 = bf16_to_f32(wv.z >> 16)     * (bf16_to_f32(rv.z >> 16)     * inv_rms);
            const float y6 = bf16_to_f32(wv.w & 0xffffu) * (bf16_to_f32(rv.w & 0xffffu) * inv_rms);
            const float y7 = bf16_to_f32(wv.w >> 16)     * (bf16_to_f32(rv.w >> 16)     * inv_rms);
            const uint4 np = make_uint4(
                tensa_f32x2_to_bf16x2(y0, y1),
                tensa_f32x2_to_bf16x2(y2, y3),
                tensa_f32x2_to_bf16x2(y4, y5),
                tensa_f32x2_to_bf16x2(y6, y7)
            );
            n4[i] = np;
            s_norm4[i] = np;
            const float m0 = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
            const float m1 = fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7)));
            local_amax = fmaxf(local_amax, fmaxf(m0, m1));
        }
    }
    local_amax = simd_max(local_amax);
    if (lane == 0u) partial[sg] = local_amax;
    __syncthreads();
    const float row_amax = fmaxf(
        fmaxf(fmaxf(partial[0], partial[1]), fmaxf(partial[2], partial[3])),
        fmaxf(fmaxf(partial[4], partial[5]), fmaxf(partial[6], partial[7]))
    );
    const float row_scale = fmaxf(row_amax * (1.0f / (6.0f * 256.0f)), 1e-6f);
    const float inv_row_scale = 1.0f / row_scale;
    if (tid == 0u) out_row_scale[row] = row_scale;

    const bf16_t* s_norm = reinterpret_cast<const bf16_t*>(s_norm4);
    const uint num_pairs = d_dim >> 5;
    uint4* pk_dst = reinterpret_cast<uint4*>(out_pk + static_cast<ulong>(row) * (d_dim >> 1));
    ushort* sf_dst = reinterpret_cast<ushort*>(out_sf + static_cast<ulong>(row) * (d_dim >> 4));
    for (uint bp = tid; bp < num_pairs; bp += 256u) {
        const uint k0 = bp << 5;
        uint pk0, pk1, pk2, pk3;
        uchar sf0, sf1;
        tensa_quant_smem_bf16x16_to_nvfp4(s_norm + k0, inv_row_scale, pk0, pk1, sf0);
        tensa_quant_smem_bf16x16_to_nvfp4(s_norm + k0 + 16u, inv_row_scale, pk2, pk3, sf1);
        pk_dst[bp] = make_uint4(pk0, pk1, pk2, pk3);
        sf_dst[bp] = static_cast<ushort>(sf0) | (static_cast<ushort>(sf1) << 8);
    }
}
#endif

TENSA_KERNEL swiglu_split_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* gate_up,
    bf16_t* out,
    uint rows,
    uint inter
) {
    const uint3 gid = thread_position_in_grid();
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= inter || r >= rows) return;
    const ulong src_base = static_cast<ulong>(r) * static_cast<ulong>(inter * 2u);
    float g = bf16_to_f32(__ldg(gate_up + src_base + static_cast<ulong>(c)));
    float u = bf16_to_f32(__ldg(gate_up + src_base + static_cast<ulong>(inter + c)));
    out[static_cast<ulong>(r) * static_cast<ulong>(inter) + static_cast<ulong>(c)] =
        f32_to_bf16(tensa_silu_f32(g) * u);
}

TENSA_KERNEL swiglu_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* gate,
    const bf16_t* up,
    bf16_t* out,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    float g = bf16_to_f32(gate[gid]);
    out[gid] = f32_to_bf16(tensa_silu_f32(g) * bf16_to_f32(up[gid]));
}

TENSA_KERNEL geglu_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* gate,
    const bf16_t* up,
    bf16_t* out,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    constexpr float K = 0.044715f;
    const float g = bf16_to_f32(gate[gid]);
    const float inner = fminf(fmaxf(fmaf(K, g * g * g, g) * SQRT_2_OVER_PI, -15.0f), 15.0f);
    const float gelu = 0.5f * g * (1.0f + tanhf(inner));
    out[gid] = f32_to_bf16(gelu * bf16_to_f32(up[gid]));
}

TENSA_KERNEL geglu_bwd_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* gate,
    const bf16_t* up,
    const bf16_t* dy,
    bf16_t* d_gate,
    bf16_t* d_up,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    constexpr float K = 0.044715f;
    const float g = bf16_to_f32(gate[gid]);
    const float u = bf16_to_f32(up[gid]);
    const float dyv = bf16_to_f32(dy[gid]);
    const float g2 = g * g;
    const float inner_raw = fmaf(K, g2 * g, g) * SQRT_2_OVER_PI;
    const float inner = fminf(fmaxf(inner_raw, -15.0f), 15.0f);
    const float t = tanhf(inner);
    const float gelu = 0.5f * g * (1.0f + t);
    const float sech2 = (inner_raw > -15.0f && inner_raw < 15.0f) ? (1.0f - t * t) : 0.0f;
    const float d_inner = SQRT_2_OVER_PI * fmaf(3.0f * K, g2, 1.0f);
    const float gelu_grad = 0.5f * (1.0f + t) + 0.5f * g * sech2 * d_inner;
    d_gate[gid] = f32_to_bf16(dyv * u * gelu_grad);
    d_up[gid] = f32_to_bf16(dyv * gelu);
}

TENSA_KERNEL silu_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* out,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    out[gid] = f32_to_bf16(tensa_silu_f32(bf16_to_f32(x[gid])));
}

TENSA_KERNEL add_scaled_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* a,
    const bf16_t* b,
    bf16_t* dst,
    float scale,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = f32_to_bf16(fmaf(scale, bf16_to_f32(b[gid]), bf16_to_f32(a[gid])));
}

TENSA_KERNEL f32_to_bf16(
    TENSA_GRID_PARAM,
    const float* src,
    bf16_t* dst,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = f32_to_bf16(src[gid]);
}

TENSA_KERNEL bf16_to_f32(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    float* dst,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    dst[gid] = bf16_to_f32(src[gid]);
}

// ============================================================================
// OCP FP8 E4M3FN (`torch.float8_e4m3fn`) Dequantization, Quantization & GEMM
// ============================================================================

__device__ __forceinline__ float fp8_e4m3_to_f32(uchar bits) {
    const uint sign = (static_cast<uint>(bits) & 0x80u) << 24;
    const uint exp  = (static_cast<uint>(bits) >> 3) & 0x0Fu;
    const uint mant = static_cast<uint>(bits) & 0x07u;
    if (exp == 0x0Fu && mant == 0x07u) {
        return __uint_as_float(sign | 0x7FC00000u);
    }
    if (exp == 0u) {
        float mag = static_cast<float>(mant) * 0.001953125f;
        return __uint_as_float(sign | __float_as_uint(mag));
    }
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}

__device__ __forceinline__ uchar f32_to_fp8_e4m3(float val) {
    const uint bits = __float_as_uint(val);
    const uchar sign = static_cast<uchar>((bits >> 24) & 0x80u);
    const uint abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) return static_cast<uchar>(sign | 0x7Fu);
    if (abs_bits >= 0x43E00000u) return static_cast<uchar>(sign | 0x7Eu);
    if (abs_bits < 0x3A800000u) return sign;
    const int f32_exp = static_cast<int>((abs_bits >> 23) & 0xFFu);
    const uint f32_mant = abs_bits & 0x007FFFFFu;
    if (f32_exp < 121) {
        const uint full_mant = 0x00800000u | f32_mant;
        const uint shift = static_cast<uint>(141 - f32_exp);
        const uint truncated = full_mant >> shift;
        const uint rem = full_mant & ((1u << shift) - 1u);
        const uint half = 1u << (shift - 1u);
        const uint rnd = (rem > half || (rem == half && (truncated & 1u) != 0u)) ? 1u : 0u;
        return static_cast<uchar>(sign | static_cast<uchar>(truncated + rnd));
    }
    const uint f8_exp = static_cast<uint>(f32_exp - 120);
    const uint tm = f32_mant >> 20;
    const uint rem = f32_mant & 0x000FFFFFu;
    const uint rnd = (rem > 0x00080000u || (rem == 0x00080000u && (tm & 1u) != 0u)) ? 1u : 0u;
    uint out = (f8_exp << 3) | tm;
    out += rnd;
    if (out > 0x7Eu) out = 0x7Eu;
    return static_cast<uchar>(sign | static_cast<uchar>(out));
}

__device__ __forceinline__ uint pack_fp8x4(float v0, float v1, float v2, float v3) {
    return static_cast<uint>(f32_to_fp8_e4m3(v0))
        | (static_cast<uint>(f32_to_fp8_e4m3(v1)) << 8)
        | (static_cast<uint>(f32_to_fp8_e4m3(v2)) << 16)
        | (static_cast<uint>(f32_to_fp8_e4m3(v3)) << 24);
}

// Bit-exact (256/256 verified), 100% branchless, zero-divergence OCP F8E4M3FN -> BF16 conversion
// directly in integer registers (compiles to ~8 predicated ALU instructions, zero control flow).
__device__ __forceinline__ ushort fp8_e4m3_to_bf16_fast(uchar bits) {
    const uint u = static_cast<uint>(bits);
    const uint s = (u & 0x80u) << 8;
    const uint mag = u & 0x7Fu;
    const uint norm = (mag + 960u) << 4;
    // Exact BF16 bit patterns for FP8 E4M3 subnormal/zero magnitudes 0..7:
    // 0:0x0000, 1:0x3B00, 2:0x3B80, 3:0x3BC0, 4:0x3C00, 5:0x3C20, 6:0x3C40, 7:0x3C60
    const unsigned long long sub_lo = 0x3BC03B803B000000ull;
    const unsigned long long sub_hi = 0x3C603C403C203C00ull;
    const uint shift = (mag & 3u) << 4;
    const uint sub = static_cast<uint>(((mag & 4u) ? (sub_hi >> shift) : (sub_lo >> shift)) & 0xFFFFu);
    uint body = (mag >= 8u) ? norm : sub;
    body = (mag == 0x7Fu) ? 0x7FC0u : body;
    return static_cast<ushort>(s | body);
}

__device__ __forceinline__ uint fp8x2_scaled_to_bf16x2_fast(ushort pair, float sc) {
    const float lo = __uint_as_float(
        static_cast<uint>(fp8_e4m3_to_bf16_fast(static_cast<uchar>(pair & 0xFFu))) << 16
    ) * sc;
    const float hi = __uint_as_float(
        static_cast<uint>(fp8_e4m3_to_bf16_fast(static_cast<uchar>(pair >> 8))) << 16
    ) * sc;
    return tensa_bf16_detail::pack_f32x2_bf16(lo, hi);
}

__device__ __forceinline__ uint4 dequant_fp8_8_to_bf16_u4(
    const uchar* w_row,
    uint gk,
    uint k_dim,
    bool row_valid,
    bool aligned8
) {
    if (row_valid && aligned8 && (gk + 8u <= k_dim)) {
        const uint2 p = __ldg(reinterpret_cast<const uint2*>(w_row + gk));
        return make_uint4(
            static_cast<uint>(fp8_e4m3_to_bf16_fast(static_cast<uchar>(p.x & 0xffu)))
                | (static_cast<uint>(fp8_e4m3_to_bf16_fast(static_cast<uchar>((p.x >> 8) & 0xffu))) << 16),
            static_cast<uint>(fp8_e4m3_to_bf16_fast(static_cast<uchar>((p.x >> 16) & 0xffu)))
                | (static_cast<uint>(fp8_e4m3_to_bf16_fast(static_cast<uchar>(p.x >> 24))) << 16),
            static_cast<uint>(fp8_e4m3_to_bf16_fast(static_cast<uchar>(p.y & 0xffu)))
                | (static_cast<uint>(fp8_e4m3_to_bf16_fast(static_cast<uchar>((p.y >> 8) & 0xffu))) << 16),
            static_cast<uint>(fp8_e4m3_to_bf16_fast(static_cast<uchar>((p.y >> 16) & 0xffu)))
                | (static_cast<uint>(fp8_e4m3_to_bf16_fast(static_cast<uchar>(p.y >> 24))) << 16)
        );
    }
    ushort out[8];
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const uint idx = gk + i;
        out[i] = (row_valid && idx < k_dim)
            ? fp8_e4m3_to_bf16_fast(__ldg(w_row + idx))
            : 0u;
    }
    return *reinterpret_cast<const uint4*>(out);
}

/// High-bandwidth 128-bit vectorized per-tensor-scaled OCP F8E4M3 -> BF16 dequantization (8
/// elems/thread, uint2 -> uint4, 100% branchless, hardware `cvt.rn.bf16x2.f32`). Saturates HBM2e
/// (~1,400 GB/s = 0.15 ms for 70M weights) so SM80 GPUs can pair it with standard host-alpha
/// `cublasLtMatmul` BF16 Tensor Cores (265+ TFLOP/s, avoiding SM80 split-K + device-alpha bugs).
TENSA_KERNEL_BOUNDS(256, 4) fp8_e4m3_to_bf16_scaled_vec8(
    TENSA_GRID_PARAM,
    const uchar* src,
    const float* scale_ptr,
    bf16_t* dst,
    uint count
) {
    const uint idx8 = thread_position_in_grid().x * 8u;
    if (idx8 >= count) return;
    const float sc = __ldg(scale_ptr);
    const bool vec8 = ((reinterpret_cast<ulong>(src) & 7ull) == 0ull)
        && ((reinterpret_cast<ulong>(dst) & 15ull) == 0ull)
        && (idx8 + 8u <= count);
    if (vec8) {
        const uint2 p = __ldg(reinterpret_cast<const uint2*>(src + idx8));
        *reinterpret_cast<uint4*>(dst + idx8) = make_uint4(
            fp8x2_scaled_to_bf16x2_fast(static_cast<ushort>(p.x & 0xFFFFu), sc),
            fp8x2_scaled_to_bf16x2_fast(static_cast<ushort>(p.x >> 16), sc),
            fp8x2_scaled_to_bf16x2_fast(static_cast<ushort>(p.y & 0xFFFFu), sc),
            fp8x2_scaled_to_bf16x2_fast(static_cast<ushort>(p.y >> 16), sc)
        );
        return;
    }
    for (uint i = idx8; i < min(idx8 + 8u, count); ++i) {
        const float v = __uint_as_float(
            static_cast<uint>(fp8_e4m3_to_bf16_fast(__ldg(src + i))) << 16
        ) * sc;
        dst[i] = f32_to_bf16(v);
    }
}

TENSA_KERNEL fp8_e4m3_to_bf16(
    TENSA_GRID_PARAM,
    const uchar* src,
    const float* scales,
    bf16_t* dst,
    uint k_dim,
    uint count,
    uint scale_mode
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    const float sc = (scale_mode == 0u) ? __ldg(scales) : __ldg(scales + (gid / k_dim));
    dst[gid] = f32_to_bf16(fp8_e4m3_to_f32(__ldg(src + gid)) * sc);
}

TENSA_KERNEL fp8_e4m3_to_f32(
    TENSA_GRID_PARAM,
    const uchar* src,
    const float* scales,
    float* dst,
    uint k_dim,
    uint count,
    uint scale_mode
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    const float sc = (scale_mode == 0u) ? __ldg(scales) : __ldg(scales + (gid / k_dim));
    dst[gid] = fp8_e4m3_to_f32(__ldg(src + gid)) * sc;
}

/// Vectorized BF16 `[count]` -> FP8 E4M3 `[count]` quantization using device scalar `scale_ptr[0]`.
TENSA_KERNEL bf16_to_fp8_e4m3(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    const float* scale_ptr,
    uchar* dst,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    const float sc = __ldg(scale_ptr);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 1.0f;

    const bool vec8 = ((reinterpret_cast<size_t>(src) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(dst) & 7u) == 0u);
    const uint idx8 = gid * 8u;
    if (vec8 && idx8 + 8u <= count) {
        const uint4 xr = __ldg(reinterpret_cast<const uint4*>(src + idx8));
        uint2 out8;
        out8.x = pack_fp8x4(
            bf16_to_f32(xr.x & 0xffffu) * inv,
            bf16_to_f32(xr.x >> 16) * inv,
            bf16_to_f32(xr.y & 0xffffu) * inv,
            bf16_to_f32(xr.y >> 16) * inv
        );
        out8.y = pack_fp8x4(
            bf16_to_f32(xr.z & 0xffffu) * inv,
            bf16_to_f32(xr.z >> 16) * inv,
            bf16_to_f32(xr.w & 0xffffu) * inv,
            bf16_to_f32(xr.w >> 16) * inv
        );
        *reinterpret_cast<uint2*>(dst + idx8) = out8;
        return;
    }
    for (uint i = idx8; i < min(idx8 + 8u, count); ++i) {
        dst[i] = f32_to_fp8_e4m3(bf16_to_f32(__ldg(src + i)) * inv);
    }
}

/// Multi-block vectorized absmax pass for dynamic FP8 quantization.
/// Launches `num_blocks <= 256` blocks of 256 threads and writes each block's partial absmax
/// into `scale_buf[1 + blockIdx.x]`.
TENSA_KERNEL_BOUNDS(256, 4) bf16_absmax_fp8_partial(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    float* scale_buf,
    uint count,
    uint num_blocks
) {
    const uint bid = threadgroup_position_in_grid().x;
    if (bid >= num_blocks) return;
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;

    float local_max = 0.0f;
    const bool aligned16 = ((reinterpret_cast<size_t>(src) & 15u) == 0u);
    const uint count8 = count >> 3;
    const uint stride8 = num_blocks * 256u;

    if (aligned16) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        for (uint i = bid * 256u + tid; i < count8; i += stride8) {
            const uint4 xr = __ldg(src4 + i);
            local_max = fmaxf(local_max, fabsf(bf16_to_f32(xr.x & 0xffffu)));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32(xr.x >> 16)));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32(xr.y & 0xffffu)));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32(xr.y >> 16)));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32(xr.z & 0xffffu)));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32(xr.z >> 16)));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32(xr.w & 0xffffu)));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32(xr.w >> 16)));
        }
        if (bid == 0u) {
            for (uint i = (count8 << 3) + tid; i < count; i += 256u) {
                local_max = fmaxf(local_max, fabsf(bf16_to_f32(__ldg(src + i))));
            }
        }
    } else {
        for (uint i = bid * 256u + tid; i < count; i += stride8) {
            local_max = fmaxf(local_max, fabsf(bf16_to_f32(__ldg(src + i))));
        }
    }

    local_max = simd_max(local_max);
    __shared__ float warp_max[8];
    if (lane == 0u) warp_max[warp] = local_max;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? warp_max[lane] : 0.0f;
        v = simd_max(v);
        if (lane == 0u) {
            scale_buf[1u + bid] = v;
        }
    }
}

/// Fused scale finalization + vectorized BF16 -> FP8 E4M3 quantization from partial block maxima.
/// Reduces `scale_buf[1..1+num_blocks]` in shared memory (L2-resident, < 1 us), writes final
/// `scale = max(amax / 448.0f, 1e-12f)` to `scale_buf[0]` from block 0, and quantizes 8 elems/thread.
TENSA_KERNEL_BOUNDS(256, 4) bf16_to_fp8_e4m3_from_partial(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    float* scale_buf,
    uchar* dst,
    uint count,
    uint num_partial_blocks
) {
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;

    float pm = (tid < num_partial_blocks) ? __ldg(scale_buf + 1u + tid) : 0.0f;
    pm = simd_max(pm);
    __shared__ float warp_max[8];
    __shared__ float s_inv;
    if (lane == 0u) warp_max[warp] = pm;
    __syncthreads();
    if (warp == 0u) {
        float amax = (lane < 8u) ? warp_max[lane] : 0.0f;
        amax = simd_max(amax);
        if (lane == 0u) {
            const float sc = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
            s_inv = 1.0f / sc;
            if (threadgroup_position_in_grid().x == 0u) {
                scale_buf[0] = sc;
            }
        }
    }
    __syncthreads();

    const float inv = s_inv;
    const uint gid = thread_position_in_grid().x;
    const uint idx8 = gid * 8u;
    if (idx8 >= count) return;

    const bool vec8 = ((reinterpret_cast<size_t>(src) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(dst) & 7u) == 0u);
    if (vec8 && idx8 + 8u <= count) {
        const uint4 xr = __ldg(reinterpret_cast<const uint4*>(src + idx8));
        uint2 out8;
        out8.x = pack_fp8x4(
            bf16_to_f32(xr.x & 0xffffu) * inv,
            bf16_to_f32(xr.x >> 16) * inv,
            bf16_to_f32(xr.y & 0xffffu) * inv,
            bf16_to_f32(xr.y >> 16) * inv
        );
        out8.y = pack_fp8x4(
            bf16_to_f32(xr.z & 0xffffu) * inv,
            bf16_to_f32(xr.z >> 16) * inv,
            bf16_to_f32(xr.w & 0xffffu) * inv,
            bf16_to_f32(xr.w >> 16) * inv
        );
        *reinterpret_cast<uint2*>(dst + idx8) = out8;
        return;
    }
    for (uint i = idx8; i < min(idx8 + 8u, count); ++i) {
        dst[i] = f32_to_fp8_e4m3(bf16_to_f32(__ldg(src + i)) * inv);
    }
}

/// Computes dynamic per-tensor FP8 activation scale `max(|x|) / 448.0f` into `out_scale[0]`.
/// Launch with 1 block of 256 threads (legacy small-buffer fallback).
TENSA_KERNEL bf16_absmax_fp8_scale(
    TENSA_GRID_PARAM,
    const bf16_t* src,
    float* out_scale,
    uint count
) {
    const uint tid = threadIdx.x;
    const uint warp = tid >> 5;
    const uint lane = tid & 31u;
    float local_max = 0.0f;
    const bool aligned16 = ((reinterpret_cast<size_t>(src) & 15u) == 0u);
    const uint count8 = count >> 3;
    if (aligned16) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        for (uint i = tid; i < count8; i += 256u) {
            const uint4 xr = __ldg(src4 + i);
            local_max = fmaxf(local_max, fabsf(bf16_to_f32(xr.x & 0xffffu)));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32(xr.x >> 16)));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32(xr.y & 0xffffu)));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32(xr.y >> 16)));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32(xr.z & 0xffffu)));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32(xr.z >> 16)));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32(xr.w & 0xffffu)));
            local_max = fmaxf(local_max, fabsf(bf16_to_f32(xr.w >> 16)));
        }
        for (uint i = (count8 << 3) + tid; i < count; i += 256u) {
            local_max = fmaxf(local_max, fabsf(bf16_to_f32(__ldg(src + i))));
        }
    } else {
        for (uint i = tid; i < count; i += 256u) {
            local_max = fmaxf(local_max, fabsf(bf16_to_f32(__ldg(src + i))));
        }
    }
    local_max = simd_max(local_max);
    __shared__ float warp_max[8];
    if (lane == 0u) warp_max[warp] = local_max;
    __syncthreads();
    if (warp == 0u) {
        float amax = (lane < 8u) ? warp_max[lane] : 0.0f;
        amax = simd_max(amax);
        if (lane == 0u) {
            out_scale[0] = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
        }
    }
}

/// Vectorized on-the-fly FP8 E4M3 GEMV (`M == 1`). Grid: (ceil(N / 4), 1, 1), Block: (128, 1, 1).
TENSA_KERNEL_BOUNDS(128, 4) fp8_gemv_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* w,
    const float* scales,
    const bf16_t* bias,
    bf16_t* y,
    uint k_dim,
    uint n_dim,
    uint has_bias,
    uint scale_mode
) {
    const uint row = threadgroup_position_in_grid().x * 4u + simdgroup_index_in_threadgroup();
    const uint tiisg = thread_index_in_simdgroup();
    if (row >= n_dim) return;
    const uchar* w_row = w + static_cast<ulong>(row) * static_cast<ulong>(k_dim);
    float acc = 0.0f;

    const bool vec8 = ((k_dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w_row) & 7u) == 0u);
    if (vec8) {
        const uint k8 = k_dim >> 3;
        const uint4* xv4 = reinterpret_cast<const uint4*>(x);
        const uint2* wv2 = reinterpret_cast<const uint2*>(w_row);
        for (uint i = tiisg; i < k8; i += 32u) {
            const uint4 xr = __ldg(xv4 + i);
            const uint2 wr = __ldg(wv2 + i);
            acc = fmaf(bf16_to_f32(xr.x & 0xffffu), fp8_e4m3_to_f32(wr.x & 0xffu), acc);
            acc = fmaf(bf16_to_f32(xr.x >> 16),     fp8_e4m3_to_f32((wr.x >> 8) & 0xffu), acc);
            acc = fmaf(bf16_to_f32(xr.y & 0xffffu), fp8_e4m3_to_f32((wr.x >> 16) & 0xffu), acc);
            acc = fmaf(bf16_to_f32(xr.y >> 16),     fp8_e4m3_to_f32(wr.x >> 24), acc);
            acc = fmaf(bf16_to_f32(xr.z & 0xffffu), fp8_e4m3_to_f32(wr.y & 0xffu), acc);
            acc = fmaf(bf16_to_f32(xr.z >> 16),     fp8_e4m3_to_f32((wr.y >> 8) & 0xffu), acc);
            acc = fmaf(bf16_to_f32(xr.w & 0xffffu), fp8_e4m3_to_f32((wr.y >> 16) & 0xffu), acc);
            acc = fmaf(bf16_to_f32(xr.w >> 16),     fp8_e4m3_to_f32(wr.y >> 24), acc);
        }
    } else {
        for (uint i = tiisg; i < k_dim; i += 32u) {
            acc = fmaf(bf16_to_f32(__ldg(x + i)), fp8_e4m3_to_f32(__ldg(w_row + i)), acc);
        }
    }
    acc = simd_sum(acc);
    if (tiisg == 0u) {
        const float sc = (scale_mode == 0u) ? __ldg(scales) : __ldg(scales + row);
        float v = acc * sc;
        if (has_bias != 0u) v += bf16_to_f32(__ldg(bias + row));
        y[row] = f32_to_bf16(v);
    }
}

/// SM80+ Tensor Core FP8 E4M3 -> BF16 dequant-on-fly GEMM (`128x128x32`, 3-stage pipeline,
/// 8 warps = 256 threads) for per-channel or small-M FP8 projections where cuBLASLt is bypassed.
/// Grid: (ceil(N / 128), ceil(M / 128), 1), Block: (256, 1, 1).
TENSA_KERNEL_BOUNDS(256, 2) fp8_gemm_nax_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* w,
    const float* scales,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias,
    uint scale_mode
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint BM = 128u;
    constexpr uint BN = 128u;
    constexpr uint BK = 32u;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint num_m = (m_dim + BM - 1u) / BM;
    const uint num_n = (n_dim + BN - 1u) / BN;
    if (tgid.y >= num_m || tgid.x >= num_n) return;

    // CTA L2 swizzling for B-matrix reuse across neighboring SMs.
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
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const bool x_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<ulong>(x) & 15ull) == 0ull);
    const bool w_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<ulong>(w) & 7ull) == 0ull);
    const uint r_load = tid >> 2;   // 0..63
    const uint c4 = tid & 3u;       // 0..3
    const uint c_off = c4 << 3;     // 0, 8, 16, 24

    __shared__ uint4 sA[3][BM * 4u];
    __shared__ uint4 sB[3][BN * 4u];

    const uint warp_m_row = (sgitg >> 2) * 64u;
    const uint warp_n_row = (sgitg & 3u) * 32u;
    float c[4][4][4] = {{{0.f}}};

    const uint num_k = (k_dim + BK - 1u) / BK;
    if (num_k == 0u) return;

    const uint gr_a0 = row0 + r_load;
    const uint gr_a1 = row0 + r_load + 64u;
    const uint safe_gr_a0 = min(gr_a0, m_dim - 1u);
    const uint safe_gr_a1 = min(gr_a1, m_dim - 1u);
    const uint gc_b0 = col0 + r_load;
    const uint gc_b1 = col0 + r_load + 64u;
    const uint safe_gc_b0 = min(gc_b0, n_dim - 1u);
    const uint safe_gc_b1 = min(gc_b1, n_dim - 1u);

    const bf16_t* x_row0 = x + static_cast<ulong>(safe_gr_a0) * static_cast<ulong>(k_dim);
    const bf16_t* x_row1 = x + static_cast<ulong>(safe_gr_a1) * static_cast<ulong>(k_dim);
    const uchar* w_row0 = w + static_cast<ulong>(safe_gc_b0) * static_cast<ulong>(k_dim);
    const uchar* w_row1 = w + static_cast<ulong>(safe_gc_b1) * static_cast<ulong>(k_dim);
    const uint sw_0 = tensa_bf16_detail::swizzle_c4(r_load, c4);
    const uint sw_1 = tensa_bf16_detail::swizzle_c4(r_load + 64u, c4);
    const bool a0_ok = (gr_a0 < m_dim);
    const bool a1_ok = (gr_a1 < m_dim);
    const bool b0_ok = (gc_b0 < n_dim);
    const bool b1_ok = (gc_b1 < n_dim);

    auto load_stage = [&](uint kt, uint st) {
        const uint k0 = kt * BK;
        const bool k_ok = (k0 + c_off < k_dim);
        const uint safe_kc = k_ok ? (k0 + c_off) : 0u;
        if (x_vec) {
            tensa_cp_async_16_z(sA[st] + sw_0, x_row0 + safe_kc, a0_ok && k_ok);
            tensa_cp_async_16_z(sA[st] + sw_1, x_row1 + safe_kc, a1_ok && k_ok);
        } else {
            tensa_bf16_detail::load_bf16_row_scalar_to_u4(sA[st] + sw_0, x_row0, k0 + c_off, k_dim, a0_ok);
            tensa_bf16_detail::load_bf16_row_scalar_to_u4(sA[st] + sw_1, x_row1, k0 + c_off, k_dim, a1_ok);
        }
        sB[st][sw_0] = dequant_fp8_8_to_bf16_u4(w_row0, k0 + c_off, k_dim, b0_ok, w_vec);
        sB[st][sw_1] = dequant_fp8_8_to_bf16_u4(w_row1, k0 + c_off, k_dim, b1_ok, w_vec);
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

        tensa_bf16_detail::mma_warp_k32<4>(sA[st], sB[st], warp_m_row, warp_n_row, lane, c);

        tensa_cp_async_wait<1>();
        __syncthreads();
        st = (st == 2u) ? 0u : (st + 1u);
    }

    const float tensor_scale = (scale_mode == 0u) ? __ldg(scales) : 1.0f;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const bool aligned_pairs = ((n_dim & 1u) == 0u) && ((reinterpret_cast<ulong>(y) & 3ull) == 0ull);

#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const uint r0 = row0 + warp_m_row + static_cast<uint>(mi) * 16u + gid;
        const uint r1 = r0 + 8u;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint cc = col0 + warp_n_row + static_cast<uint>(ni) * 8u + tid4 * 2u;
            if (cc + 1u < n_dim) {
                const float sc0 = (scale_mode == 0u) ? tensor_scale : __ldg(scales + cc);
                const float sc1 = (scale_mode == 0u) ? tensor_scale : __ldg(scales + cc + 1u);
                const float b0 = (has_bias != 0u) ? bf16_to_f32(__ldg(bias + cc)) : 0.0f;
                const float b1 = (has_bias != 0u) ? bf16_to_f32(__ldg(bias + cc + 1u)) : 0.0f;
                if (r0 < m_dim) {
                    const uint packed = tensa_f32x2_to_bf16x2(
                        fmaf(c[mi][ni][0], sc0, b0),
                        fmaf(c[mi][ni][1], sc1, b1)
                    );
                    bf16_t* dst = y + static_cast<ulong>(r0) * static_cast<ulong>(n_dim) + cc;
                    if (aligned_pairs) {
                        *reinterpret_cast<uint*>(dst) = packed;
                    } else {
                        dst[0] = static_cast<ushort>(packed & 0xffffu);
                        dst[1] = static_cast<ushort>(packed >> 16);
                    }
                }
                if (r1 < m_dim) {
                    const uint packed = tensa_f32x2_to_bf16x2(
                        fmaf(c[mi][ni][2], sc0, b0),
                        fmaf(c[mi][ni][3], sc1, b1)
                    );
                    bf16_t* dst = y + static_cast<ulong>(r1) * static_cast<ulong>(n_dim) + cc;
                    if (aligned_pairs) {
                        *reinterpret_cast<uint*>(dst) = packed;
                    } else {
                        dst[0] = static_cast<ushort>(packed & 0xffffu);
                        dst[1] = static_cast<ushort>(packed >> 16);
                    }
                }
            } else if (cc < n_dim) {
                const float sc0 = (scale_mode == 0u) ? tensor_scale : __ldg(scales + cc);
                const float b0 = (has_bias != 0u) ? bf16_to_f32(__ldg(bias + cc)) : 0.0f;
                if (r0 < m_dim) {
                    y[static_cast<ulong>(r0) * static_cast<ulong>(n_dim) + cc] = f32_to_bf16(fmaf(c[mi][ni][0], sc0, b0));
                }
                if (r1 < m_dim) {
                    y[static_cast<ulong>(r1) * static_cast<ulong>(n_dim) + cc] = f32_to_bf16(fmaf(c[mi][ni][2], sc0, b0));
                }
            }
        }
    }
#endif
}

/// Tiled on-the-fly FP8 E4M3 GEMM (`Y[M, N] = (X[M, K] @ W_fp8[N, K]^T) * scale + bias[N]`):
/// fallback kernel for small shapes or pre-SM80 GPUs.
/// Grid: (ceil(N / 32), ceil(M / 32), 1), Block: (128, 1, 1).
TENSA_KERNEL_BOUNDS(128, 4) fp8_gemm_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* w,
    const float* scales,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias,
    uint scale_mode
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 32u;
    __shared__ float sA[BM][BK + 1u];
    __shared__ float sB[BN][BK + 1u];

    const uint row0 = threadgroup_position_in_grid().y * BM;
    const uint col0 = threadgroup_position_in_grid().x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    const uint tid = threadIdx.x;
    const uint ty = tid / 8u;     // 0..15 (2 rows per thread)
    const uint tx = tid % 8u;     // 0..7  (4 cols per thread)
    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    for (uint k0 = 0u; k0 < k_dim; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128u) {
            uint r = idx / BK;
            uint c = idx % BK;
            uint gr = row0 + r;
            uint gk = k0 + c;
            sA[r][c] = (gr < m_dim && gk < k_dim)
                ? bf16_to_f32(__ldg(x + static_cast<ulong>(gr) * k_dim + gk))
                : 0.0f;
            uint gc = col0 + r;
            sB[r][c] = (gc < n_dim && gk < k_dim)
                ? fp8_e4m3_to_f32(__ldg(w + static_cast<ulong>(gc) * k_dim + gk))
                : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (uint kk = 0u; kk < BK; ++kk) {
            float a0 = sA[ty * 2u][kk];
            float a1 = sA[ty * 2u + 1u][kk];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                float bj = sB[tx * 4u + j][kk];
                acc[0][j] = fmaf(a0, bj, acc[0][j]);
                acc[1][j] = fmaf(a1, bj, acc[1][j]);
            }
        }
        __syncthreads();
    }

    const float tensor_scale = (scale_mode == 0u) ? __ldg(scales) : 1.0f;
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
        uint rr = row0 + ty * 2u + i;
        if (rr >= m_dim) continue;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            uint cc = col0 + tx * 4u + j;
            if (cc >= n_dim) continue;
            float sc = (scale_mode == 0u) ? tensor_scale : __ldg(scales + cc);
            float v = acc[i][j] * sc;
            if (has_bias != 0u) v += bf16_to_f32(__ldg(bias + cc));
            y[static_cast<ulong>(rr) * n_dim + cc] = f32_to_bf16(v);
        }
    }
}

// ============================================================================
// Fused Single-Token Quantized Gate+Up GeGLU (`clade:DES-479`)
// Uses `tensa_gelu_tanh_f32` from `common.cuh`.
// ============================================================================

TENSA_KERNEL_BOUNDS(128, 4) qmv_geglu_8b(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    bf16_t* y,
    uint k_dim,
    uint n_dim,
    uint group_size
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint row0 = (tgid * 4u + sgitg) * 2u;
    if (row0 >= n_dim) return;

    const uint num_groups = k_dim / group_size;
    const uint r0 = row0;
    const uint r1 = min(row0 + 1u, n_dim - 1u);
    const uint u0 = r0 + n_dim;
    const uint u1 = r1 + n_dim;

    const uchar* wg0 = wq + static_cast<ulong>(r0) * static_cast<ulong>(k_dim);
    const uchar* wg1 = wq + static_cast<ulong>(r1) * static_cast<ulong>(k_dim);
    const uchar* wu0 = wq + static_cast<ulong>(u0) * static_cast<ulong>(k_dim);
    const uchar* wu1 = wq + static_cast<ulong>(u1) * static_cast<ulong>(k_dim);

    const bf16_t* sg0 = scales + static_cast<ulong>(r0) * static_cast<ulong>(num_groups);
    const bf16_t* sg1 = scales + static_cast<ulong>(r1) * static_cast<ulong>(num_groups);
    const bf16_t* su0 = scales + static_cast<ulong>(u0) * static_cast<ulong>(num_groups);
    const bf16_t* su1 = scales + static_cast<ulong>(u1) * static_cast<ulong>(num_groups);

    const bf16_t* zg0 = zeros + static_cast<ulong>(r0) * static_cast<ulong>(num_groups);
    const bf16_t* zg1 = zeros + static_cast<ulong>(r1) * static_cast<ulong>(num_groups);
    const bf16_t* zu0 = zeros + static_cast<ulong>(u0) * static_cast<ulong>(num_groups);
    const bf16_t* zu1 = zeros + static_cast<ulong>(u1) * static_cast<ulong>(num_groups);

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;

    const bool pow2_gs = (group_size >= 8u) && ((group_size & (group_size - 1u)) == 0u);
    const bool fast_vec = pow2_gs
        && ((k_dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(wg0) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(wg1) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(wu0) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(wu1) & 7u) == 0u);

    if (fast_vec) {
        const uint gs_shift = static_cast<uint>(__ffs(static_cast<int>(group_size)) - 1);
        for (uint k = lane * 8u; k < k_dim; k += 256u) {
            const uint g = k >> gs_shift;
            const uint4 xr = __ldg(reinterpret_cast<const uint4*>(x + k));
            const float x0 = bf16_to_f32(xr.x & 0xffffu), x1 = bf16_to_f32(xr.x >> 16);
            const float x2 = bf16_to_f32(xr.y & 0xffffu), x3 = bf16_to_f32(xr.y >> 16);
            const float x4 = bf16_to_f32(xr.z & 0xffffu), x5 = bf16_to_f32(xr.z >> 16);
            const float x6 = bf16_to_f32(xr.w & 0xffffu), x7 = bf16_to_f32(xr.w >> 16);
            const float xsum = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));

            auto dot_q8x8 = [&](const uchar* wp) -> float {
                const uint2 p = __ldg(reinterpret_cast<const uint2*>(wp + k));
                return fmaf(x0, float(p.x & 0xffu),
                       fmaf(x1, float((p.x >> 8) & 0xffu),
                       fmaf(x2, float((p.x >> 16) & 0xffu),
                       fmaf(x3, float(p.x >> 24),
                       fmaf(x4, float(p.y & 0xffu),
                       fmaf(x5, float((p.y >> 8) & 0xffu),
                       fmaf(x6, float((p.y >> 16) & 0xffu),
                            x7 * float(p.y >> 24))))))));
            };

            ga0 = fmaf(dot_q8x8(wg0), bf16_to_f32(__ldg(sg0 + g)), fmaf(xsum, bf16_to_f32(__ldg(zg0 + g)), ga0));
            ga1 = fmaf(dot_q8x8(wg1), bf16_to_f32(__ldg(sg1 + g)), fmaf(xsum, bf16_to_f32(__ldg(zg1 + g)), ga1));
            ua0 = fmaf(dot_q8x8(wu0), bf16_to_f32(__ldg(su0 + g)), fmaf(xsum, bf16_to_f32(__ldg(zu0 + g)), ua0));
            ua1 = fmaf(dot_q8x8(wu1), bf16_to_f32(__ldg(su1 + g)), fmaf(xsum, bf16_to_f32(__ldg(zu1 + g)), ua1));
        }
    } else {
        for (uint k = lane; k < k_dim; k += 32u) {
            const uint g = k / group_size;
            const float xv = bf16_to_f32(__ldg(x + k));
            ga0 = fmaf(xv, fmaf(float(__ldg(wg0 + k)), bf16_to_f32(__ldg(sg0 + g)), bf16_to_f32(__ldg(zg0 + g))), ga0);
            ga1 = fmaf(xv, fmaf(float(__ldg(wg1 + k)), bf16_to_f32(__ldg(sg1 + g)), bf16_to_f32(__ldg(zg1 + g))), ga1);
            ua0 = fmaf(xv, fmaf(float(__ldg(wu0 + k)), bf16_to_f32(__ldg(su0 + g)), bf16_to_f32(__ldg(zu0 + g))), ua0);
            ua1 = fmaf(xv, fmaf(float(__ldg(wu1 + k)), bf16_to_f32(__ldg(su1 + g)), bf16_to_f32(__ldg(zu1 + g))), ua1);
        }
    }

    ga0 = simd_sum(ga0);
    ga1 = simd_sum(ga1);
    ua0 = simd_sum(ua0);
    ua1 = simd_sum(ua1);
    if (lane == 0u) {
        float g0 = bf16_to_f32(f32_to_bf16(ga0));
        float u0_v = bf16_to_f32(f32_to_bf16(ua0));
        y[row0] = f32_to_bf16(tensa_gelu_tanh_f32(g0) * u0_v);
        if (row0 + 1u < n_dim) {
            float g1 = bf16_to_f32(f32_to_bf16(ga1));
            float u1_v = bf16_to_f32(f32_to_bf16(ua1));
            y[row0 + 1u] = f32_to_bf16(tensa_gelu_tanh_f32(g1) * u1_v);
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 4) qmv_geglu_4b(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    bf16_t* y,
    uint k_dim,
    uint n_dim,
    uint group_size
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint row0 = (tgid * 4u + sgitg) * 2u;
    if (row0 >= n_dim) return;

    const uint num_groups = k_dim / group_size;
    const uint packed_cols = k_dim >> 1;
    const uint r0 = row0;
    const uint r1 = min(row0 + 1u, n_dim - 1u);
    const uint u0 = r0 + n_dim;
    const uint u1 = r1 + n_dim;

    const uchar* wg0 = wq + static_cast<ulong>(r0) * static_cast<ulong>(packed_cols);
    const uchar* wg1 = wq + static_cast<ulong>(r1) * static_cast<ulong>(packed_cols);
    const uchar* wu0 = wq + static_cast<ulong>(u0) * static_cast<ulong>(packed_cols);
    const uchar* wu1 = wq + static_cast<ulong>(u1) * static_cast<ulong>(packed_cols);

    const bf16_t* sg0 = scales + static_cast<ulong>(r0) * static_cast<ulong>(num_groups);
    const bf16_t* sg1 = scales + static_cast<ulong>(r1) * static_cast<ulong>(num_groups);
    const bf16_t* su0 = scales + static_cast<ulong>(u0) * static_cast<ulong>(num_groups);
    const bf16_t* su1 = scales + static_cast<ulong>(u1) * static_cast<ulong>(num_groups);

    const bf16_t* zg0 = zeros + static_cast<ulong>(r0) * static_cast<ulong>(num_groups);
    const bf16_t* zg1 = zeros + static_cast<ulong>(r1) * static_cast<ulong>(num_groups);
    const bf16_t* zu0 = zeros + static_cast<ulong>(u0) * static_cast<ulong>(num_groups);
    const bf16_t* zu1 = zeros + static_cast<ulong>(u1) * static_cast<ulong>(num_groups);

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;

    const bool pow2_gs = (group_size >= 16u) && ((group_size & (group_size - 1u)) == 0u);
    const bool fast_vec32 = pow2_gs
        && (group_size >= 64u)
        && ((k_dim & 31u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(wg0) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(wg1) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(wu0) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(wu1) & 15u) == 0u);
    const bool fast_vec16 = pow2_gs
        && ((k_dim & 15u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(wg0) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(wg1) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(wu0) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(wu1) & 7u) == 0u);

    if (fast_vec32) {
        const uint gs_shift = static_cast<uint>(__ffs(static_cast<int>(group_size)) - 1);
        for (uint k = lane * 32u; k < k_dim; k += 1024u) {
            const uint g = k >> gs_shift;
            const uint4 xa = __ldg(reinterpret_cast<const uint4*>(x + k));
            const uint4 xb = __ldg(reinterpret_cast<const uint4*>(x + k + 8u));
            const uint4 xc = __ldg(reinterpret_cast<const uint4*>(x + k + 16u));
            const uint4 xd = __ldg(reinterpret_cast<const uint4*>(x + k + 24u));
            const float xsum = (tensa_bf16_detail::bf16_sum_u4(xa) + tensa_bf16_detail::bf16_sum_u4(xb))
                             + (tensa_bf16_detail::bf16_sum_u4(xc) + tensa_bf16_detail::bf16_sum_u4(xd));
            auto dot_q4x32 = [&](const uchar* wp) -> float {
                const uint4 p = __ldg(reinterpret_cast<const uint4*>(wp + (k >> 1)));
                return (tensa_bf16_detail::q4_dot8_bias16(p.x, xa) + tensa_bf16_detail::q4_dot8_bias16(p.y, xb))
                     + (tensa_bf16_detail::q4_dot8_bias16(p.z, xc) + tensa_bf16_detail::q4_dot8_bias16(p.w, xd));
            };
            const float scg0 = bf16_to_f32(__ldg(sg0 + g)), zrg0 = fmaf(-16.0f, scg0, bf16_to_f32(__ldg(zg0 + g)));
            const float scg1 = bf16_to_f32(__ldg(sg1 + g)), zrg1 = fmaf(-16.0f, scg1, bf16_to_f32(__ldg(zg1 + g)));
            const float scu0 = bf16_to_f32(__ldg(su0 + g)), zru0 = fmaf(-16.0f, scu0, bf16_to_f32(__ldg(zu0 + g)));
            const float scu1 = bf16_to_f32(__ldg(su1 + g)), zru1 = fmaf(-16.0f, scu1, bf16_to_f32(__ldg(zu1 + g)));
            ga0 = fmaf(dot_q4x32(wg0), scg0, fmaf(xsum, zrg0, ga0));
            ga1 = fmaf(dot_q4x32(wg1), scg1, fmaf(xsum, zrg1, ga1));
            ua0 = fmaf(dot_q4x32(wu0), scu0, fmaf(xsum, zru0, ua0));
            ua1 = fmaf(dot_q4x32(wu1), scu1, fmaf(xsum, zru1, ua1));
        }
    } else if (fast_vec16) {
        const uint gs_shift = static_cast<uint>(__ffs(static_cast<int>(group_size)) - 1);
        for (uint k = lane * 16u; k < k_dim; k += 512u) {
            const uint g = k >> gs_shift;
            const uint4 xa = __ldg(reinterpret_cast<const uint4*>(x + k));
            const uint4 xb = __ldg(reinterpret_cast<const uint4*>(x + k + 8u));
            const float x0 = bf16_to_f32(xa.x & 0xffffu), x1 = bf16_to_f32(xa.x >> 16);
            const float x2 = bf16_to_f32(xa.y & 0xffffu), x3 = bf16_to_f32(xa.y >> 16);
            const float x4 = bf16_to_f32(xa.z & 0xffffu), x5 = bf16_to_f32(xa.z >> 16);
            const float x6 = bf16_to_f32(xa.w & 0xffffu), x7 = bf16_to_f32(xa.w >> 16);
            const float x8 = bf16_to_f32(xb.x & 0xffffu), x9 = bf16_to_f32(xb.x >> 16);
            const float xa0 = bf16_to_f32(xb.y & 0xffffu), xa1 = bf16_to_f32(xb.y >> 16);
            const float xa2 = bf16_to_f32(xb.z & 0xffffu), xa3 = bf16_to_f32(xb.z >> 16);
            const float xa4 = bf16_to_f32(xb.w & 0xffffu), xa5 = bf16_to_f32(xb.w >> 16);
            const float xsum =
                (((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))) +
                (((x8 + x9) + (xa0 + xa1)) + ((xa2 + xa3) + (xa4 + xa5)));

            auto dot_q4x16 = [&](const uchar* wp) -> float {
                const uint2 p = __ldg(reinterpret_cast<const uint2*>(wp + (k >> 1)));
                float d0 =
                    fmaf(x0, float( p.x        & 0xFu),
                    fmaf(x1, float((p.x >>  4) & 0xFu),
                    fmaf(x2, float((p.x >>  8) & 0xFu),
                    fmaf(x3, float((p.x >> 12) & 0xFu),
                    fmaf(x4, float((p.x >> 16) & 0xFu),
                    fmaf(x5, float((p.x >> 20) & 0xFu),
                    fmaf(x6, float((p.x >> 24) & 0xFu),
                         x7 * float(p.x >> 28))))))));
                float d1 =
                    fmaf(x8,  float( p.y        & 0xFu),
                    fmaf(x9,  float((p.y >>  4) & 0xFu),
                    fmaf(xa0, float((p.y >>  8) & 0xFu),
                    fmaf(xa1, float((p.y >> 12) & 0xFu),
                    fmaf(xa2, float((p.y >> 16) & 0xFu),
                    fmaf(xa3, float((p.y >> 20) & 0xFu),
                    fmaf(xa4, float((p.y >> 24) & 0xFu),
                         xa5 * float(p.y >> 28))))))));
                return d0 + d1;
            };

            ga0 = fmaf(dot_q4x16(wg0), bf16_to_f32(__ldg(sg0 + g)), fmaf(xsum, bf16_to_f32(__ldg(zg0 + g)), ga0));
            ga1 = fmaf(dot_q4x16(wg1), bf16_to_f32(__ldg(sg1 + g)), fmaf(xsum, bf16_to_f32(__ldg(zg1 + g)), ga1));
            ua0 = fmaf(dot_q4x16(wu0), bf16_to_f32(__ldg(su0 + g)), fmaf(xsum, bf16_to_f32(__ldg(zu0 + g)), ua0));
            ua1 = fmaf(dot_q4x16(wu1), bf16_to_f32(__ldg(su1 + g)), fmaf(xsum, bf16_to_f32(__ldg(zu1 + g)), ua1));
        }
    } else {
        for (uint pb = lane; pb < packed_cols; pb += 32u) {
            const uint k = pb << 1;
            const uint g = k / group_size;
            const float x_lo = bf16_to_f32(__ldg(x + k));
            const float x_hi = bf16_to_f32(__ldg(x + k + 1u));
            const float xsum = x_lo + x_hi;
            uchar bg0 = __ldg(wg0 + pb), bg1 = __ldg(wg1 + pb);
            uchar bu0 = __ldg(wu0 + pb), bu1 = __ldg(wu1 + pb);
            ga0 = fmaf(fmaf(x_lo, float(bg0 & 0xFu), x_hi * float(bg0 >> 4)),
                       bf16_to_f32(__ldg(sg0 + g)), fmaf(xsum, bf16_to_f32(__ldg(zg0 + g)), ga0));
            ga1 = fmaf(fmaf(x_lo, float(bg1 & 0xFu), x_hi * float(bg1 >> 4)),
                       bf16_to_f32(__ldg(sg1 + g)), fmaf(xsum, bf16_to_f32(__ldg(zg1 + g)), ga1));
            ua0 = fmaf(fmaf(x_lo, float(bu0 & 0xFu), x_hi * float(bu0 >> 4)),
                       bf16_to_f32(__ldg(su0 + g)), fmaf(xsum, bf16_to_f32(__ldg(zu0 + g)), ua0));
            ua1 = fmaf(fmaf(x_lo, float(bu1 & 0xFu), x_hi * float(bu1 >> 4)),
                       bf16_to_f32(__ldg(su1 + g)), fmaf(xsum, bf16_to_f32(__ldg(zu1 + g)), ua1));
        }
    }

    ga0 = simd_sum(ga0);
    ga1 = simd_sum(ga1);
    ua0 = simd_sum(ua0);
    ua1 = simd_sum(ua1);
    if (lane == 0u) {
        float g0 = bf16_to_f32(f32_to_bf16(ga0));
        float u0_v = bf16_to_f32(f32_to_bf16(ua0));
        y[row0] = f32_to_bf16(tensa_gelu_tanh_f32(g0) * u0_v);
        if (row0 + 1u < n_dim) {
            float g1 = bf16_to_f32(f32_to_bf16(ga1));
            float u1_v = bf16_to_f32(f32_to_bf16(ua1));
            y[row0 + 1u] = f32_to_bf16(tensa_gelu_tanh_f32(g1) * u1_v);
        }
    }
}

// ============================================================================
// Fused LM-Head Matvec + Tile-Local Argmax (`clade:DES-479`)
// ============================================================================

__device__ __forceinline__ void tensa_tg_argmax_reduce_4(
    float best_v,
    uint best_i,
    uint sgitg,
    uint lane,
    uint tgid,
    float* partial_vals,
    uint* partial_idxs,
    float* tg_vals,
    uint* tg_idxs
) {
    if (lane == 0u) {
        tg_vals[sgitg] = best_v;
        tg_idxs[sgitg] = best_i;
    }
    __syncthreads();
    if (sgitg == 0u && lane == 0u) {
        float bv = tg_vals[0];
        uint bi = tg_idxs[0];
        #pragma unroll
        for (uint g = 1u; g < 4u; ++g) {
            float v = tg_vals[g];
            uint idx = tg_idxs[g];
            if (v > bv || (v == bv && idx < bi)) {
                bv = v;
                bi = idx;
            }
        }
        partial_vals[tgid] = bv;
        partial_idxs[tgid] = bi;
    }
}

TENSA_KERNEL_BOUNDS(128, 4) qmv_lm_head_argmax_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* w,
    float* partial_vals,
    uint* partial_idxs,
    uint k_dim,
    uint n_dim,
    uint num_tgs
) {
    __shared__ float tg_vals[4];
    __shared__ uint tg_idxs[4];
    __shared__ __align__(16) uint4 sx[512];  // Up to 4096 BF16 elements (8 KiB SMEM)
    const uint tgid = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    if (tgid >= num_tgs) return;

    const uint chunk = (n_dim + num_tgs - 1u) / num_tgs;
    const uint start = tgid * chunk;
    const uint end = min(start + chunk, n_dim);

    float best_v = -INFINITY;
    uint best_i = 0xffffffffu;
    const bool vec8 = ((k_dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w) & 15u) == 0u);
    const bool use_smem = vec8 && (k_dim <= 4096u);
    if (use_smem) {
        const uint k8 = k_dim >> 3;
        const uint4* xv4 = reinterpret_cast<const uint4*>(x);
        for (uint i = tid; i < k8; i += 128u) {
            sx[i] = __ldg(xv4 + i);
        }
        __syncthreads();

        // 4-row unrolled SMEM-cached GEMV: reads x from 1-cycle SMEM, issues 4 independent
        // 128-bit weight streams per warp to saturate Blackwell 1.8 TB/s GDDR7!
        const ulong row_stride8 = static_cast<ulong>(k8);
        const uint4* wbase = reinterpret_cast<const uint4*>(w);
        uint row = start + sgitg * 4u;
        for (; row + 3u < end; row += 16u) {
            const uint4* w0 = wbase + static_cast<ulong>(row) * row_stride8;
            const uint4* w1 = w0 + row_stride8;
            const uint4* w2 = w1 + row_stride8;
            const uint4* w3 = w2 + row_stride8;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint i = lane; i < k8; i += 32u) {
                const uint4 xr = sx[i];
                const float x0 = bf16_to_f32(xr.x & 0xffffu), x1 = bf16_to_f32(xr.x >> 16);
                const float x2 = bf16_to_f32(xr.y & 0xffffu), x3 = bf16_to_f32(xr.y >> 16);
                const float x4 = bf16_to_f32(xr.z & 0xffffu), x5 = bf16_to_f32(xr.z >> 16);
                const float x6 = bf16_to_f32(xr.w & 0xffffu), x7 = bf16_to_f32(xr.w >> 16);
                auto dot_w = [&](const uint4 wv, float acc) -> float {
                    acc = fmaf(x0, bf16_to_f32(wv.x & 0xffffu), acc);
                    acc = fmaf(x1, bf16_to_f32(wv.x >> 16),     acc);
                    acc = fmaf(x2, bf16_to_f32(wv.y & 0xffffu), acc);
                    acc = fmaf(x3, bf16_to_f32(wv.y >> 16),     acc);
                    acc = fmaf(x4, bf16_to_f32(wv.z & 0xffffu), acc);
                    acc = fmaf(x5, bf16_to_f32(wv.z >> 16),     acc);
                    acc = fmaf(x6, bf16_to_f32(wv.w & 0xffffu), acc);
                    acc = fmaf(x7, bf16_to_f32(wv.w >> 16),     acc);
                    return acc;
                };
                a0 = dot_w(__ldg(w0 + i), a0);
                a1 = dot_w(__ldg(w1 + i), a1);
                a2 = dot_w(__ldg(w2 + i), a2);
                a3 = dot_w(__ldg(w3 + i), a3);
            }
            const float t0 = simd_sum(a0);
            const float t1 = simd_sum(a1);
            const float t2 = simd_sum(a2);
            const float t3 = simd_sum(a3);
            if (lane == 0u) {
                float r0 = bf16_to_f32(f32_to_bf16(t0));
                if (r0 > best_v || (r0 == best_v && row < best_i)) { best_v = r0; best_i = row; }
                float r1 = bf16_to_f32(f32_to_bf16(t1));
                if (r1 > best_v || (r1 == best_v && (row + 1u) < best_i)) { best_v = r1; best_i = row + 1u; }
                float r2 = bf16_to_f32(f32_to_bf16(t2));
                if (r2 > best_v || (r2 == best_v && (row + 2u) < best_i)) { best_v = r2; best_i = row + 2u; }
                float r3 = bf16_to_f32(f32_to_bf16(t3));
                if (r3 > best_v || (r3 == best_v && (row + 3u) < best_i)) { best_v = r3; best_i = row + 3u; }
            }
        }
        for (uint r = row; r < min(row + 4u, end); ++r) {
            const uint4* wr = wbase + static_cast<ulong>(r) * row_stride8;
            float acc = 0.0f;
            for (uint i = lane; i < k8; i += 32u) {
                const uint4 xr = sx[i];
                const uint4 wv = __ldg(wr + i);
                acc = fmaf(bf16_to_f32(xr.x & 0xffffu), bf16_to_f32(wv.x & 0xffffu), acc);
                acc = fmaf(bf16_to_f32(xr.x >> 16),     bf16_to_f32(wv.x >> 16),     acc);
                acc = fmaf(bf16_to_f32(xr.y & 0xffffu), bf16_to_f32(wv.y & 0xffffu), acc);
                acc = fmaf(bf16_to_f32(xr.y >> 16),     bf16_to_f32(wv.y >> 16),     acc);
                acc = fmaf(bf16_to_f32(xr.z & 0xffffu), bf16_to_f32(wv.z & 0xffffu), acc);
                acc = fmaf(bf16_to_f32(xr.z >> 16),     bf16_to_f32(wv.z >> 16),     acc);
                acc = fmaf(bf16_to_f32(xr.w & 0xffffu), bf16_to_f32(wv.w & 0xffffu), acc);
                acc = fmaf(bf16_to_f32(xr.w >> 16),     bf16_to_f32(wv.w >> 16),     acc);
            }
            const float total = simd_sum(acc);
            if (lane == 0u) {
                float rounded = bf16_to_f32(f32_to_bf16(total));
                if (rounded > best_v || (rounded == best_v && r < best_i)) {
                    best_v = rounded;
                    best_i = r;
                }
            }
        }
        tensa_tg_argmax_reduce_4(best_v, best_i, sgitg, lane, tgid, partial_vals, partial_idxs, tg_vals, tg_idxs);
        return;
    }

    const bool vec4 = !vec8
        && ((k_dim & 3u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(w) & 7u) == 0u);

    for (uint row = start + sgitg; row < end; row += 4u) {
        const bf16_t* wr = w + static_cast<ulong>(row) * static_cast<ulong>(k_dim);
        float acc = 0.0f;
        if (vec8) {
            const uint k8 = k_dim >> 3;
            const uint4* xv4 = reinterpret_cast<const uint4*>(x);
            const uint4* wv4 = reinterpret_cast<const uint4*>(wr);
            for (uint i = lane; i < k8; i += 32u) {
                const uint4 xr = __ldg(xv4 + i);
                const uint4 wv = __ldg(wv4 + i);
                acc = fmaf(bf16_to_f32(xr.x & 0xffffu), bf16_to_f32(wv.x & 0xffffu), acc);
                acc = fmaf(bf16_to_f32(xr.x >> 16),     bf16_to_f32(wv.x >> 16),     acc);
                acc = fmaf(bf16_to_f32(xr.y & 0xffffu), bf16_to_f32(wv.y & 0xffffu), acc);
                acc = fmaf(bf16_to_f32(xr.y >> 16),     bf16_to_f32(wv.y >> 16),     acc);
                acc = fmaf(bf16_to_f32(xr.z & 0xffffu), bf16_to_f32(wv.z & 0xffffu), acc);
                acc = fmaf(bf16_to_f32(xr.z >> 16),     bf16_to_f32(wv.z >> 16),     acc);
                acc = fmaf(bf16_to_f32(xr.w & 0xffffu), bf16_to_f32(wv.w & 0xffffu), acc);
                acc = fmaf(bf16_to_f32(xr.w >> 16),     bf16_to_f32(wv.w >> 16),     acc);
            }
        } else if (vec4) {
            for (uint k = lane * 4u; k < k_dim; k += 128u) {
                acc += tensa_dot4(bf16x4_to_f32x4(x + k), bf16x4_to_f32x4(wr + k));
            }
        } else {
            for (uint k = lane; k < k_dim; k += 32u) {
                acc = fmaf(bf16_to_f32(__ldg(x + k)), bf16_to_f32(__ldg(wr + k)), acc);
            }
        }
        float total = simd_sum(acc);
        if (lane == 0u) {
            float rounded = bf16_to_f32(f32_to_bf16(total));
            if (rounded > best_v || (rounded == best_v && row < best_i)) {
                best_v = rounded;
                best_i = row;
            }
        }
    }

    tensa_tg_argmax_reduce_4(best_v, best_i, sgitg, lane, tgid, partial_vals, partial_idxs, tg_vals, tg_idxs);
}

TENSA_KERNEL_BOUNDS(128, 4) qmv_lm_head_argmax_8b(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    float* partial_vals,
    uint* partial_idxs,
    uint k_dim,
    uint n_dim,
    uint group_size,
    uint num_tgs
) {
    __shared__ float tg_vals[4];
    __shared__ uint tg_idxs[4];
    const uint tgid = threadgroup_position_in_grid().x;
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    if (tgid >= num_tgs) return;

    const uint num_groups = k_dim / group_size;
    const uint chunk = (n_dim + num_tgs - 1u) / num_tgs;
    const uint start = tgid * chunk;
    const uint end = min(start + chunk, n_dim);

    float best_v = -INFINITY;
    uint best_i = 0xffffffffu;
    const bool pow2_gs = (group_size >= 8u) && ((group_size & (group_size - 1u)) == 0u);
    const bool fast_vec = pow2_gs
        && ((k_dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(wq) & 7u) == 0u);
    const uint gs_shift = fast_vec ? static_cast<uint>(__ffs(static_cast<int>(group_size)) - 1) : 0u;

    for (uint row = start + sgitg; row < end; row += 4u) {
        const uchar* wr = wq + static_cast<ulong>(row) * static_cast<ulong>(k_dim);
        const bf16_t* sr = scales + static_cast<ulong>(row) * static_cast<ulong>(num_groups);
        const bf16_t* zr = zeros + static_cast<ulong>(row) * static_cast<ulong>(num_groups);
        float acc = 0.0f;
        if (fast_vec) {
            for (uint k = lane * 8u; k < k_dim; k += 256u) {
                const uint g = k >> gs_shift;
                const uint4 xr = __ldg(reinterpret_cast<const uint4*>(x + k));
                const float x0 = bf16_to_f32(xr.x & 0xffffu), x1 = bf16_to_f32(xr.x >> 16);
                const float x2 = bf16_to_f32(xr.y & 0xffffu), x3 = bf16_to_f32(xr.y >> 16);
                const float x4 = bf16_to_f32(xr.z & 0xffffu), x5 = bf16_to_f32(xr.z >> 16);
                const float x6 = bf16_to_f32(xr.w & 0xffffu), x7 = bf16_to_f32(xr.w >> 16);
                const float xsum = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
                const uint2 p = __ldg(reinterpret_cast<const uint2*>(wr + k));
                const float dot8 =
                    fmaf(x0, float(p.x & 0xffu),
                    fmaf(x1, float((p.x >> 8) & 0xffu),
                    fmaf(x2, float((p.x >> 16) & 0xffu),
                    fmaf(x3, float(p.x >> 24),
                    fmaf(x4, float(p.y & 0xffu),
                    fmaf(x5, float((p.y >> 8) & 0xffu),
                    fmaf(x6, float((p.y >> 16) & 0xffu),
                         x7 * float(p.y >> 24))))))));
                acc = fmaf(dot8, bf16_to_f32(__ldg(sr + g)), fmaf(xsum, bf16_to_f32(__ldg(zr + g)), acc));
            }
        } else {
            for (uint k = lane; k < k_dim; k += 32u) {
                const uint g = k / group_size;
                acc = fmaf(bf16_to_f32(__ldg(x + k)),
                           fmaf(float(__ldg(wr + k)), bf16_to_f32(__ldg(sr + g)), bf16_to_f32(__ldg(zr + g))),
                           acc);
            }
        }
        float total = simd_sum(acc);
        if (lane == 0u) {
            float rounded = bf16_to_f32(f32_to_bf16(total));
            if (rounded > best_v || (rounded == best_v && row < best_i)) {
                best_v = rounded;
                best_i = row;
            }
        }
    }

    tensa_tg_argmax_reduce_4(best_v, best_i, sgitg, lane, tgid, partial_vals, partial_idxs, tg_vals, tg_idxs);
}

TENSA_KERNEL_BOUNDS(128, 4) qmv_lm_head_argmax_4b(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    float* partial_vals,
    uint* partial_idxs,
    uint k_dim,
    uint n_dim,
    uint group_size,
    uint num_tgs
) {
    __shared__ alignas(16) bf16_t x_s[8192];
    __shared__ float tg_vals[4];
    __shared__ uint tg_idxs[4];
    const uint tgid = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    if (tgid >= num_tgs) return;

    const bool use_smem = (k_dim <= 8192u);
    if (use_smem) {
        for (uint i = tid; i < k_dim; i += 128u) {
            x_s[i] = __ldg(x + i);
        }
        __syncthreads();
    }
    const bf16_t* x_src = use_smem ? x_s : x;

    const uint num_groups = k_dim / group_size;
    const uint packed_cols = k_dim >> 1;
    const uint chunk = (n_dim + num_tgs - 1u) / num_tgs;
    const uint start = tgid * chunk;
    const uint end = min(start + chunk, n_dim);

    float best_v = -INFINITY;
    uint best_i = 0xffffffffu;
    const bool pow2_gs = (group_size >= 16u) && ((group_size & (group_size - 1u)) == 0u);
    const bool fast_vec32 = pow2_gs
        && (group_size >= 64u)
        && ((k_dim & 31u) == 0u)
        && ((reinterpret_cast<size_t>(x_src) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(wq) & 15u) == 0u);
    const bool fast_vec16 = pow2_gs
        && ((k_dim & 15u) == 0u)
        && ((reinterpret_cast<size_t>(x_src) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(wq) & 7u) == 0u);
    const uint gs_shift = (fast_vec32 || fast_vec16)
        ? static_cast<uint>(__ffs(static_cast<int>(group_size)) - 1) : 0u;

    if (fast_vec32) {
        for (uint row0 = start + sgitg * 4u; row0 < end; row0 += 16u) {
            const uint r0 = row0;
            const uint r1 = min(row0 + 1u, end - 1u);
            const uint r2 = min(row0 + 2u, end - 1u);
            const uint r3 = min(row0 + 3u, end - 1u);
            const uchar* w0 = wq + static_cast<ulong>(r0) * static_cast<ulong>(packed_cols);
            const uchar* w1 = wq + static_cast<ulong>(r1) * static_cast<ulong>(packed_cols);
            const uchar* w2 = wq + static_cast<ulong>(r2) * static_cast<ulong>(packed_cols);
            const uchar* w3 = wq + static_cast<ulong>(r3) * static_cast<ulong>(packed_cols);
            const bf16_t* s0 = scales + static_cast<ulong>(r0) * static_cast<ulong>(num_groups);
            const bf16_t* s1 = scales + static_cast<ulong>(r1) * static_cast<ulong>(num_groups);
            const bf16_t* s2 = scales + static_cast<ulong>(r2) * static_cast<ulong>(num_groups);
            const bf16_t* s3 = scales + static_cast<ulong>(r3) * static_cast<ulong>(num_groups);
            const bf16_t* z0 = zeros + static_cast<ulong>(r0) * static_cast<ulong>(num_groups);
            const bf16_t* z1 = zeros + static_cast<ulong>(r1) * static_cast<ulong>(num_groups);
            const bf16_t* z2 = zeros + static_cast<ulong>(r2) * static_cast<ulong>(num_groups);
            const bf16_t* z3 = zeros + static_cast<ulong>(r3) * static_cast<ulong>(num_groups);
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (uint k = lane * 32u; k < k_dim; k += 1024u) {
                const uint g = k >> gs_shift;
                const uint4 xa = *reinterpret_cast<const uint4*>(x_src + k);
                const uint4 xb = *reinterpret_cast<const uint4*>(x_src + k + 8u);
                const uint4 xc = *reinterpret_cast<const uint4*>(x_src + k + 16u);
                const uint4 xd = *reinterpret_cast<const uint4*>(x_src + k + 24u);
                const float xsum = (tensa_bf16_detail::bf16_sum_u4(xa) + tensa_bf16_detail::bf16_sum_u4(xb))
                                 + (tensa_bf16_detail::bf16_sum_u4(xc) + tensa_bf16_detail::bf16_sum_u4(xd));
                const uint4 p0 = __ldg(reinterpret_cast<const uint4*>(w0 + (k >> 1)));
                const uint4 p1 = __ldg(reinterpret_cast<const uint4*>(w1 + (k >> 1)));
                const uint4 p2 = __ldg(reinterpret_cast<const uint4*>(w2 + (k >> 1)));
                const uint4 p3 = __ldg(reinterpret_cast<const uint4*>(w3 + (k >> 1)));
                const float d0 = (tensa_bf16_detail::q4_dot8_bias16(p0.x, xa) + tensa_bf16_detail::q4_dot8_bias16(p0.y, xb))
                               + (tensa_bf16_detail::q4_dot8_bias16(p0.z, xc) + tensa_bf16_detail::q4_dot8_bias16(p0.w, xd));
                const float d1 = (tensa_bf16_detail::q4_dot8_bias16(p1.x, xa) + tensa_bf16_detail::q4_dot8_bias16(p1.y, xb))
                               + (tensa_bf16_detail::q4_dot8_bias16(p1.z, xc) + tensa_bf16_detail::q4_dot8_bias16(p1.w, xd));
                const float d2 = (tensa_bf16_detail::q4_dot8_bias16(p2.x, xa) + tensa_bf16_detail::q4_dot8_bias16(p2.y, xb))
                               + (tensa_bf16_detail::q4_dot8_bias16(p2.z, xc) + tensa_bf16_detail::q4_dot8_bias16(p2.w, xd));
                const float d3 = (tensa_bf16_detail::q4_dot8_bias16(p3.x, xa) + tensa_bf16_detail::q4_dot8_bias16(p3.y, xb))
                               + (tensa_bf16_detail::q4_dot8_bias16(p3.z, xc) + tensa_bf16_detail::q4_dot8_bias16(p3.w, xd));
                const float sc0 = bf16_to_f32(__ldg(s0 + g)), zr0 = fmaf(-16.0f, sc0, bf16_to_f32(__ldg(z0 + g)));
                const float sc1 = bf16_to_f32(__ldg(s1 + g)), zr1 = fmaf(-16.0f, sc1, bf16_to_f32(__ldg(z1 + g)));
                const float sc2 = bf16_to_f32(__ldg(s2 + g)), zr2 = fmaf(-16.0f, sc2, bf16_to_f32(__ldg(z2 + g)));
                const float sc3 = bf16_to_f32(__ldg(s3 + g)), zr3 = fmaf(-16.0f, sc3, bf16_to_f32(__ldg(z3 + g)));
                acc0 = fmaf(d0, sc0, fmaf(xsum, zr0, acc0));
                acc1 = fmaf(d1, sc1, fmaf(xsum, zr1, acc1));
                acc2 = fmaf(d2, sc2, fmaf(xsum, zr2, acc2));
                acc3 = fmaf(d3, sc3, fmaf(xsum, zr3, acc3));
            }
            const float t0 = simd_sum(acc0);
            const float t1 = simd_sum(acc1);
            const float t2 = simd_sum(acc2);
            const float t3 = simd_sum(acc3);
            if (lane == 0u) {
                auto update_best = [&](float tot, uint row_idx) {
                    const float rounded = bf16_to_f32(f32_to_bf16(tot));
                    if (rounded > best_v || (rounded == best_v && row_idx < best_i)) {
                        best_v = rounded;
                        best_i = row_idx;
                    }
                };
                update_best(t0, r0);
                if (row0 + 1u < end) update_best(t1, r1);
                if (row0 + 2u < end) update_best(t2, r2);
                if (row0 + 3u < end) update_best(t3, r3);
            }
        }
    } else for (uint row = start + sgitg; row < end; row += 4u) {
        const uchar* wr = wq + static_cast<ulong>(row) * static_cast<ulong>(packed_cols);
        const bf16_t* sr = scales + static_cast<ulong>(row) * static_cast<ulong>(num_groups);
        const bf16_t* zr = zeros + static_cast<ulong>(row) * static_cast<ulong>(num_groups);
        float acc = 0.0f;
        if (fast_vec16) {
            for (uint k = lane * 16u; k < k_dim; k += 512u) {
                const uint g = k >> gs_shift;
                const uint4 xa = *reinterpret_cast<const uint4*>(x_src + k);
                const uint4 xb = *reinterpret_cast<const uint4*>(x_src + k + 8u);
                const float x0 = bf16_to_f32(xa.x & 0xffffu), x1 = bf16_to_f32(xa.x >> 16);
                const float x2 = bf16_to_f32(xa.y & 0xffffu), x3 = bf16_to_f32(xa.y >> 16);
                const float x4 = bf16_to_f32(xa.z & 0xffffu), x5 = bf16_to_f32(xa.z >> 16);
                const float x6 = bf16_to_f32(xa.w & 0xffffu), x7 = bf16_to_f32(xa.w >> 16);
                const float x8 = bf16_to_f32(xb.x & 0xffffu), x9 = bf16_to_f32(xb.x >> 16);
                const float xa0 = bf16_to_f32(xb.y & 0xffffu), xa1 = bf16_to_f32(xb.y >> 16);
                const float xa2 = bf16_to_f32(xb.z & 0xffffu), xa3 = bf16_to_f32(xb.z >> 16);
                const float xa4 = bf16_to_f32(xb.w & 0xffffu), xa5 = bf16_to_f32(xb.w >> 16);
                const float xsum =
                    (((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7))) +
                    (((x8 + x9) + (xa0 + xa1)) + ((xa2 + xa3) + (xa4 + xa5)));
                const uint2 p = __ldg(reinterpret_cast<const uint2*>(wr + (k >> 1)));
                float d0 =
                    fmaf(x0, float( p.x        & 0xFu),
                    fmaf(x1, float((p.x >>  4) & 0xFu),
                    fmaf(x2, float((p.x >>  8) & 0xFu),
                    fmaf(x3, float((p.x >> 12) & 0xFu),
                    fmaf(x4, float((p.x >> 16) & 0xFu),
                    fmaf(x5, float((p.x >> 20) & 0xFu),
                    fmaf(x6, float((p.x >> 24) & 0xFu),
                         x7 * float(p.x >> 28))))))));
                float d1 =
                    fmaf(x8,  float( p.y        & 0xFu),
                    fmaf(x9,  float((p.y >>  4) & 0xFu),
                    fmaf(xa0, float((p.y >>  8) & 0xFu),
                    fmaf(xa1, float((p.y >> 12) & 0xFu),
                    fmaf(xa2, float((p.y >> 16) & 0xFu),
                    fmaf(xa3, float((p.y >> 20) & 0xFu),
                    fmaf(xa4, float((p.y >> 24) & 0xFu),
                         xa5 * float(p.y >> 28))))))));
                acc = fmaf(d0 + d1, bf16_to_f32(__ldg(sr + g)), fmaf(xsum, bf16_to_f32(__ldg(zr + g)), acc));
            }
        } else {
            for (uint pb = lane; pb < packed_cols; pb += 32u) {
                const uint k = pb << 1;
                const uint g = k / group_size;
                const float x_lo = bf16_to_f32(__ldg(x + k));
                const float x_hi = bf16_to_f32(__ldg(x + k + 1u));
                const uchar b = __ldg(wr + pb);
                acc = fmaf(fmaf(x_lo, float(b & 0xFu), x_hi * float(b >> 4)),
                           bf16_to_f32(__ldg(sr + g)), fmaf(x_lo + x_hi, bf16_to_f32(__ldg(zr + g)), acc));
            }
        }
        float total = simd_sum(acc);
        if (lane == 0u) {
            float rounded = bf16_to_f32(f32_to_bf16(total));
            if (rounded > best_v || (rounded == best_v && row < best_i)) {
                best_v = rounded;
                best_i = row;
            }
        }
    }

    tensa_tg_argmax_reduce_4(best_v, best_i, sgitg, lane, tgid, partial_vals, partial_idxs, tg_vals, tg_idxs);
}

// Persistent SMEM-cached 4-bit affine LM-head logits kernel (M == 1, N > 8192):
// caches `x[0..k_dim]` once in SMEM (`k_dim <= 4096`) and streams 4 rows/warp with 128-bit
// `uint4` loads to saturate HBM3 bandwidth on large vocabularies (e.g. 131K).
// Grid: (num_tgs, 1, 1), Block: (128, 1, 1).
TENSA_KERNEL_BOUNDS(128, 4) qmv_lm_head_logits_4b(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    bf16_t* y,
    uint k_dim,
    uint n_dim,
    uint group_size,
    uint num_tgs
) {
    __shared__ alignas(16) bf16_t x_s[8192];
    const uint tgid = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    if (tgid >= num_tgs) return;

    const bool use_smem = (k_dim <= 8192u);
    if (use_smem) {
        for (uint i = tid; i < k_dim; i += 128u) {
            x_s[i] = __ldg(x + i);
        }
        __syncthreads();
    }
    const bf16_t* x_src = use_smem ? x_s : x;

    const uint num_groups = k_dim / group_size;
    const uint packed_cols = k_dim >> 1;
    const uint chunk = (n_dim + num_tgs - 1u) / num_tgs;
    const uint start = tgid * chunk;
    const uint end = min(start + chunk, n_dim);

    const bool pow2_gs = (group_size >= 64u) && ((group_size & (group_size - 1u)) == 0u);
    const bool fast_vec32 = pow2_gs
        && ((k_dim & 31u) == 0u)
        && ((reinterpret_cast<size_t>(wq) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(x_src) & 15u) == 0u);
    const uint gs_shift = fast_vec32 ? static_cast<uint>(__ffs(static_cast<int>(group_size)) - 1) : 0u;

    for (uint row0 = start + sgitg * 4u; row0 < end; row0 += 16u) {
        const uint r0 = row0;
        const uint r1 = min(row0 + 1u, end - 1u);
        const uint r2 = min(row0 + 2u, end - 1u);
        const uint r3 = min(row0 + 3u, end - 1u);
        const uchar* w0 = wq + static_cast<ulong>(r0) * static_cast<ulong>(packed_cols);
        const uchar* w1 = wq + static_cast<ulong>(r1) * static_cast<ulong>(packed_cols);
        const uchar* w2 = wq + static_cast<ulong>(r2) * static_cast<ulong>(packed_cols);
        const uchar* w3 = wq + static_cast<ulong>(r3) * static_cast<ulong>(packed_cols);
        const bf16_t* s0 = scales + static_cast<ulong>(r0) * static_cast<ulong>(num_groups);
        const bf16_t* s1 = scales + static_cast<ulong>(r1) * static_cast<ulong>(num_groups);
        const bf16_t* s2 = scales + static_cast<ulong>(r2) * static_cast<ulong>(num_groups);
        const bf16_t* s3 = scales + static_cast<ulong>(r3) * static_cast<ulong>(num_groups);
        const bf16_t* z0 = zeros + static_cast<ulong>(r0) * static_cast<ulong>(num_groups);
        const bf16_t* z1 = zeros + static_cast<ulong>(r1) * static_cast<ulong>(num_groups);
        const bf16_t* z2 = zeros + static_cast<ulong>(r2) * static_cast<ulong>(num_groups);
        const bf16_t* z3 = zeros + static_cast<ulong>(r3) * static_cast<ulong>(num_groups);

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (fast_vec32) {
            for (uint k = lane * 32u; k < k_dim; k += 1024u) {
                const uint g = k >> gs_shift;
                const uint4 xa = *reinterpret_cast<const uint4*>(x_src + k);
                const uint4 xb = *reinterpret_cast<const uint4*>(x_src + k + 8u);
                const uint4 xc = *reinterpret_cast<const uint4*>(x_src + k + 16u);
                const uint4 xd = *reinterpret_cast<const uint4*>(x_src + k + 24u);
                const float xsum = (tensa_bf16_detail::bf16_sum_u4(xa) + tensa_bf16_detail::bf16_sum_u4(xb))
                                 + (tensa_bf16_detail::bf16_sum_u4(xc) + tensa_bf16_detail::bf16_sum_u4(xd));

                const uint4 p0 = __ldg(reinterpret_cast<const uint4*>(w0 + (k >> 1)));
                const uint4 p1 = __ldg(reinterpret_cast<const uint4*>(w1 + (k >> 1)));
                const uint4 p2 = __ldg(reinterpret_cast<const uint4*>(w2 + (k >> 1)));
                const uint4 p3 = __ldg(reinterpret_cast<const uint4*>(w3 + (k >> 1)));

                const float d0 = (tensa_bf16_detail::q4_dot8_bias16(p0.x, xa) + tensa_bf16_detail::q4_dot8_bias16(p0.y, xb))
                               + (tensa_bf16_detail::q4_dot8_bias16(p0.z, xc) + tensa_bf16_detail::q4_dot8_bias16(p0.w, xd));
                const float d1 = (tensa_bf16_detail::q4_dot8_bias16(p1.x, xa) + tensa_bf16_detail::q4_dot8_bias16(p1.y, xb))
                               + (tensa_bf16_detail::q4_dot8_bias16(p1.z, xc) + tensa_bf16_detail::q4_dot8_bias16(p1.w, xd));
                const float d2 = (tensa_bf16_detail::q4_dot8_bias16(p2.x, xa) + tensa_bf16_detail::q4_dot8_bias16(p2.y, xb))
                               + (tensa_bf16_detail::q4_dot8_bias16(p2.z, xc) + tensa_bf16_detail::q4_dot8_bias16(p2.w, xd));
                const float d3 = (tensa_bf16_detail::q4_dot8_bias16(p3.x, xa) + tensa_bf16_detail::q4_dot8_bias16(p3.y, xb))
                               + (tensa_bf16_detail::q4_dot8_bias16(p3.z, xc) + tensa_bf16_detail::q4_dot8_bias16(p3.w, xd));

                const float sc0 = bf16_to_f32(__ldg(s0 + g)), zr0 = fmaf(-16.0f, sc0, bf16_to_f32(__ldg(z0 + g)));
                const float sc1 = bf16_to_f32(__ldg(s1 + g)), zr1 = fmaf(-16.0f, sc1, bf16_to_f32(__ldg(z1 + g)));
                const float sc2 = bf16_to_f32(__ldg(s2 + g)), zr2 = fmaf(-16.0f, sc2, bf16_to_f32(__ldg(z2 + g)));
                const float sc3 = bf16_to_f32(__ldg(s3 + g)), zr3 = fmaf(-16.0f, sc3, bf16_to_f32(__ldg(z3 + g)));
                acc0 = fmaf(d0, sc0, fmaf(xsum, zr0, acc0));
                acc1 = fmaf(d1, sc1, fmaf(xsum, zr1, acc1));
                acc2 = fmaf(d2, sc2, fmaf(xsum, zr2, acc2));
                acc3 = fmaf(d3, sc3, fmaf(xsum, zr3, acc3));
            }
        } else {
            for (uint pb = lane; pb < packed_cols; pb += 32u) {
                const uint k = pb << 1;
                const uint g = k / group_size;
                const float x_lo = bf16_to_f32(x_src[k]);
                const float x_hi = bf16_to_f32(x_src[k + 1u]);
                const float xsum = x_lo + x_hi;
                const uchar b0 = __ldg(w0 + pb), b1 = __ldg(w1 + pb);
                const uchar b2 = __ldg(w2 + pb), b3 = __ldg(w3 + pb);
                acc0 = fmaf(fmaf(x_lo, float(b0 & 0xFu), x_hi * float(b0 >> 4)),
                            bf16_to_f32(__ldg(s0 + g)), fmaf(xsum, bf16_to_f32(__ldg(z0 + g)), acc0));
                acc1 = fmaf(fmaf(x_lo, float(b1 & 0xFu), x_hi * float(b1 >> 4)),
                            bf16_to_f32(__ldg(s1 + g)), fmaf(xsum, bf16_to_f32(__ldg(z1 + g)), acc1));
                acc2 = fmaf(fmaf(x_lo, float(b2 & 0xFu), x_hi * float(b2 >> 4)),
                            bf16_to_f32(__ldg(s2 + g)), fmaf(xsum, bf16_to_f32(__ldg(z2 + g)), acc2));
                acc3 = fmaf(fmaf(x_lo, float(b3 & 0xFu), x_hi * float(b3 >> 4)),
                            bf16_to_f32(__ldg(s3 + g)), fmaf(xsum, bf16_to_f32(__ldg(z3 + g)), acc3));
            }
        }
        acc0 = simd_sum(acc0);
        acc1 = simd_sum(acc1);
        acc2 = simd_sum(acc2);
        acc3 = simd_sum(acc3);
        if (lane == 0u) {
            y[r0] = f32_to_bf16(acc0);
            if (row0 + 1u < end) y[row0 + 1u] = f32_to_bf16(acc1);
            if (row0 + 2u < end) y[row0 + 2u] = f32_to_bf16(acc2);
            if (row0 + 3u < end) y[row0 + 3u] = f32_to_bf16(acc3);
        }
    }
}

TENSA_KERNEL_BOUNDS(256, 1) argmax_reduce_partials_f32(
    TENSA_GRID_PARAM,
    const float* partial_vals,
    const uint* partial_idxs,
    uint* out_idx,
    uint count
) {
    __shared__ float s_vals[256];
    __shared__ uint s_idxs[256];
    const uint tid = threadIdx.x;

    float bv = -INFINITY;
    uint bi = 0xffffffffu;
    for (uint i = tid; i < count; i += 256u) {
        float v = __ldg(partial_vals + i);
        uint idx = __ldg(partial_idxs + i);
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    s_vals[tid] = bv;
    s_idxs[tid] = bi;
    __syncthreads();

    for (uint stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            float ov = s_vals[tid + stride];
            uint oi = s_idxs[tid + stride];
            float cv = s_vals[tid];
            uint ci = s_idxs[tid];
            if (ov > cv || (ov == cv && oi < ci)) {
                s_vals[tid] = ov;
                s_idxs[tid] = oi;
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        out_idx[0] = (s_idxs[0] == 0xffffffffu) ? 0u : s_idxs[0];
    }
}

TENSA_KERNEL_BOUNDS(128, 4) qmv_geglu_mul_4b(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    const bf16_t* mul_in,
    bf16_t* y,
    uint k_dim,
    uint n_dim,
    uint group_size
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint row = tgid * 4u + sgitg;
    if (row >= n_dim) return;

    const uint num_groups = k_dim / group_size;
    const uint packed_cols = k_dim >> 1;
    const uchar* w_row = wq + static_cast<ulong>(row) * static_cast<ulong>(packed_cols);
    const bf16_t* s_row = scales + static_cast<ulong>(row) * static_cast<ulong>(num_groups);
    const bf16_t* z_row = zeros + static_cast<ulong>(row) * static_cast<ulong>(num_groups);

    float acc = 0.0f;
    for (uint k_base = 0u; k_base < k_dim; k_base += 256u) {
        uint k_idx = k_base + (lane << 3);
        if (k_idx < k_dim) {
            float4 xa = bf16x4_to_f32x4(x + k_idx);
            float4 xb = bf16x4_to_f32x4(x + k_idx + 4u);
            float xsum = (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);
            uint g = k_idx / group_size;
            uint packed = *reinterpret_cast<const uint*>(w_row + (k_idx >> 1));
            float d = fmaf(float((packed      ) & 0xFu), xa.x,
                      fmaf(float((packed >>  4) & 0xFu), xa.y,
                      fmaf(float((packed >>  8) & 0xFu), xa.z,
                      fmaf(float((packed >> 12) & 0xFu), xa.w,
                      fmaf(float((packed >> 16) & 0xFu), xb.x,
                      fmaf(float((packed >> 20) & 0xFu), xb.y,
                      fmaf(float((packed >> 24) & 0xFu), xb.z,
                           float((packed >> 28) & 0xFu) * xb.w)))))));
            acc = fmaf(d, bf16_to_f32(__ldg(s_row + g)), fmaf(xsum, bf16_to_f32(__ldg(z_row + g)), acc));
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        float g_val = bf16_to_f32(f32_to_bf16(acc));
        float m_val = bf16_to_f32(mul_in[row]);
        y[row] = f32_to_bf16(tensa_gelu_tanh_f32(g_val) * m_val);
    }
}

TENSA_KERNEL_BOUNDS(128, 4) qmv_geglu_mul_8b(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    const bf16_t* mul_in,
    bf16_t* y,
    uint k_dim,
    uint n_dim,
    uint group_size
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint row = tgid * 4u + sgitg;
    if (row >= n_dim) return;

    const uint num_groups = k_dim / group_size;
    const uchar* w_row = wq + static_cast<ulong>(row) * static_cast<ulong>(k_dim);
    const bf16_t* s_row = scales + static_cast<ulong>(row) * static_cast<ulong>(num_groups);
    const bf16_t* z_row = zeros + static_cast<ulong>(row) * static_cast<ulong>(num_groups);

    float acc = 0.0f;
    for (uint k_base = 0u; k_base < k_dim; k_base += 256u) {
        uint k_idx = k_base + (lane << 3);
        if (k_idx < k_dim) {
            float4 xa = bf16x4_to_f32x4(x + k_idx);
            float4 xb = bf16x4_to_f32x4(x + k_idx + 4u);
            float xsum = (xa.x + xa.y + xa.z + xa.w) + (xb.x + xb.y + xb.z + xb.w);
            uint g = k_idx / group_size;
            uchar4 wa = *reinterpret_cast<const uchar4*>(w_row + k_idx);
            uchar4 wb = *reinterpret_cast<const uchar4*>(w_row + k_idx + 4u);
            float d = fmaf(float(wa.x), xa.x, fmaf(float(wa.y), xa.y, fmaf(float(wa.z), xa.z, float(wa.w) * xa.w)))
                    + fmaf(float(wb.x), xb.x, fmaf(float(wb.y), xb.y, fmaf(float(wb.z), xb.z, float(wb.w) * xb.w)));
            acc = fmaf(d, bf16_to_f32(__ldg(s_row + g)), fmaf(xsum, bf16_to_f32(__ldg(z_row + g)), acc));
        }
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        float g_val = bf16_to_f32(f32_to_bf16(acc));
        float m_val = bf16_to_f32(mul_in[row]);
        y[row] = f32_to_bf16(tensa_gelu_tanh_f32(g_val) * m_val);
    }
}

// Packed Q5/Q6 projections use one warp per output row (8 codes/lane when x is 8B-aligned).
namespace tensa_bf16_detail {

template <int BITS>
__device__ __forceinline__ float packed_dot(
    const bf16_t* x, const uchar* w, const bf16_t* scales, const bf16_t* biases,
    uint row, uint k, uint gs, uint lane
) {
    float acc = 0.0f;
    const ulong base = static_cast<ulong>(row) * static_cast<ulong>(k);
    const uint shift = static_cast<uint>(__ffs(static_cast<int>(gs)) - 1);
    if ((reinterpret_cast<size_t>(x) & 7u) == 0u) {
        for (uint i = lane * 8u; i < k; i += 256u) {
            const float4 a = bf16x4_to_f32x4(x + i);
            const float4 b = bf16x4_to_f32x4(x + i + 4u);
            const float4 qa = unpack4_affine<BITS>(w, base + i);
            const float4 qb = unpack4_affine<BITS>(w, base + i + 4u);
            const float sum = (a.x + a.y + a.z + a.w) + (b.x + b.y + b.z + b.w);
            const ulong g = (base + i) >> shift;
            acc = fmaf(
                tensa_dot4(a, qa) + tensa_dot4(b, qb),
                bf16_to_f32(__ldg(scales + g)),
                fmaf(sum, bf16_to_f32(__ldg(biases + g)), acc)
            );
        }
    } else {
        for (uint i = lane; i < k; i += 32u) {
            const ulong idx = base + i;
            const ulong g = idx >> shift;
            const float q = static_cast<float>(affine_code(w, idx, BITS));
            const float weight = fmaf(
                q, bf16_to_f32(__ldg(scales + g)), bf16_to_f32(__ldg(biases + g)));
            acc = fmaf(bf16_to_f32(__ldg(x + i)), weight, acc);
        }
    }
    return simd_sum(acc);
}

}  // namespace tensa_bf16_detail

__device__ __forceinline__ float tensa_q56_dot(
    const bf16_t* x, const uchar* w, const bf16_t* scales, const bf16_t* biases,
    uint row, uint k, uint gs, uint lane, uint bits
) {
    return (bits == 5u)
        ? tensa_bf16_detail::packed_dot<5>(x, w, scales, biases, row, k, gs, lane)
        : tensa_bf16_detail::packed_dot<6>(x, w, scales, biases, row, k, gs, lane);
}

TENSA_KERNEL_BOUNDS(128, 4) qmv_affine_packed(
    TENSA_GRID_PARAM,
    const bf16_t* x, const uchar* w, const bf16_t* scales, const bf16_t* biases,
    bf16_t* out, uint k, uint n, uint gs, uint bits
) {
    const uint3 tg = threadgroup_position_in_grid();
    const uint row = tg.x * 4u + simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    if (row >= n) return;
    const float v = tensa_q56_dot(x + ulong(tg.y) * k, w, scales, biases, row, k, gs, lane, bits);
    if (lane == 0u) out[ulong(tg.y) * n + row] = f32_to_bf16(v);
}

TENSA_KERNEL embed_lookup_packed(
    TENSA_GRID_PARAM,
    const int* ids, const uchar* w, const bf16_t* scales, const bf16_t* biases,
    bf16_t* out, uint seq, uint dim, uint vocab, uint gs, float scale, uint bits
) {
    const uint3 pos = thread_position_in_grid();
    if (pos.y >= seq || pos.x >= dim) return;
    const uint id = uint(ids[pos.y]);
    const ulong index = ulong(id < vocab ? id : 0u) * dim + pos.x;
    const ulong g = index >> static_cast<uint>(__ffs(static_cast<int>(gs)) - 1);
    const float q = float(tensa_bf16_detail::affine_code(w, index, bits));
    out[ulong(pos.y) * dim + pos.x] = f32_to_bf16(
        fmaf(q, bf16_to_f32(__ldg(scales + g)), bf16_to_f32(__ldg(biases + g))) * scale);
}

TENSA_KERNEL_BOUNDS(128, 4) qmv_geglu_packed(
    TENSA_GRID_PARAM,
    const bf16_t* x, const uchar* w, const bf16_t* scales, const bf16_t* biases,
    const bf16_t* mul, bf16_t* out, uint k, uint n, uint gs, uint bits, uint external
) {
    const uint row = threadgroup_position_in_grid().x * 4u + simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    if (row >= n) return;
    const float gate = tensa_q56_dot(x, w, scales, biases, row, k, gs, lane, bits);
    const bf16_t up = external ? mul[row]
        : f32_to_bf16(tensa_q56_dot(x, w, scales, biases, row + n, k, gs, lane, bits));
    if (lane == 0u) out[row] = f32_to_bf16(
        tensa_gelu_tanh_f32(bf16_to_f32(f32_to_bf16(gate))) * bf16_to_f32(up));
}

TENSA_KERNEL_BOUNDS(128, 4) qmv_lm_head_argmax_packed(
    TENSA_GRID_PARAM,
    const bf16_t* x, const uchar* w, const bf16_t* scales, const bf16_t* biases,
    float* vals, uint* idxs, uint k, uint n, uint gs, uint count, uint bits
) {
    __shared__ float tg_vals[4];
    __shared__ uint tg_idxs[4];
    const uint tg = threadgroup_position_in_grid().x;
    const uint sg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    if (tg >= count) return;
    float best = -INFINITY;
    uint idx = 0xffffffffu;
    for (uint row = 4u * tg + sg; row < n; row += 4u * count) {
        const float score = bf16_to_f32(f32_to_bf16(
            tensa_q56_dot(x, w, scales, biases, row, k, gs, lane, bits)));
        if (score > best || (score == best && row < idx)) {
            best = score;
            idx = row;
        }
    }
    tensa_tg_argmax_reduce_4(best, idx, sg, lane, tg, vals, idxs, tg_vals, tg_idxs);
}

// ============================================================================
// Fused `tensa-guidance` Sparse Masked LM-Head Argmax (`clade:DES-541` #I8)
// Skips entire weight rows when `allow_mask` bit is 0 -> 0 HBM traffic for denied tokens!
// ============================================================================

__device__ __forceinline__ bool tensa_mask_allows(const uint* allow_mask, uint row) {
    return ((__ldg(allow_mask + (row >> 5)) >> (row & 31u)) & 1u) != 0u;
}

TENSA_KERNEL_BOUNDS(128, 4) qmv_lm_head_argmax_bf16_masked(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* w,
    const uint* allow_mask,
    float* partial_vals,
    uint* partial_idxs,
    uint k_dim,
    uint n_dim,
    uint num_tgs
) {
    __shared__ float tg_vals[4];
    __shared__ uint tg_idxs[4];
    const uint tgid = threadgroup_position_in_grid().x;
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    if (tgid >= num_tgs) return;

    const uint chunk = (n_dim + num_tgs - 1u) / num_tgs;
    const uint start = tgid * chunk;
    const uint end = min(start + chunk, n_dim);

    float best_v = -INFINITY;
    uint best_i = 0xffffffffu;
    const bool vec8 = ((k_dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w) & 15u) == 0u);

    for (uint row = start + sgitg; row < end; row += 4u) {
        if (!tensa_mask_allows(allow_mask, row)) continue;
        const bf16_t* wr = w + static_cast<ulong>(row) * static_cast<ulong>(k_dim);
        float acc = 0.0f;
        if (vec8) {
            const uint k8 = k_dim >> 3;
            const uint4* xv4 = reinterpret_cast<const uint4*>(x);
            const uint4* wv4 = reinterpret_cast<const uint4*>(wr);
            for (uint i = lane; i < k8; i += 32u) {
                const uint4 xr = __ldg(xv4 + i);
                const uint4 wv = __ldg(wv4 + i);
                acc = fmaf(bf16_to_f32(xr.x & 0xffffu), bf16_to_f32(wv.x & 0xffffu), acc);
                acc = fmaf(bf16_to_f32(xr.x >> 16),     bf16_to_f32(wv.x >> 16),     acc);
                acc = fmaf(bf16_to_f32(xr.y & 0xffffu), bf16_to_f32(wv.y & 0xffffu), acc);
                acc = fmaf(bf16_to_f32(xr.y >> 16),     bf16_to_f32(wv.y >> 16),     acc);
                acc = fmaf(bf16_to_f32(xr.z & 0xffffu), bf16_to_f32(wv.z & 0xffffu), acc);
                acc = fmaf(bf16_to_f32(xr.z >> 16),     bf16_to_f32(wv.z >> 16),     acc);
                acc = fmaf(bf16_to_f32(xr.w & 0xffffu), bf16_to_f32(wv.w & 0xffffu), acc);
                acc = fmaf(bf16_to_f32(xr.w >> 16),     bf16_to_f32(wv.w >> 16),     acc);
            }
        } else {
            for (uint k = lane; k < k_dim; k += 32u) {
                acc = fmaf(bf16_to_f32(__ldg(x + k)), bf16_to_f32(__ldg(wr + k)), acc);
            }
        }
        float total = simd_sum(acc);
        if (lane == 0u) {
            float rounded = bf16_to_f32(f32_to_bf16(total));
            if (rounded > best_v || (rounded == best_v && row < best_i)) {
                best_v = rounded;
                best_i = row;
            }
        }
    }
    tensa_tg_argmax_reduce_4(best_v, best_i, sgitg, lane, tgid, partial_vals, partial_idxs, tg_vals, tg_idxs);
}

TENSA_KERNEL_BOUNDS(128, 4) qmv_lm_head_argmax_8b_masked(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    const uint* allow_mask,
    float* partial_vals,
    uint* partial_idxs,
    uint k_dim,
    uint n_dim,
    uint group_size,
    uint num_tgs
) {
    __shared__ float tg_vals[4];
    __shared__ uint tg_idxs[4];
    const uint tgid = threadgroup_position_in_grid().x;
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    if (tgid >= num_tgs) return;

    const uint num_groups = k_dim / group_size;
    const uint chunk = (n_dim + num_tgs - 1u) / num_tgs;
    const uint start = tgid * chunk;
    const uint end = min(start + chunk, n_dim);

    float best_v = -INFINITY;
    uint best_i = 0xffffffffu;
    const bool pow2_gs = (group_size >= 8u) && ((group_size & (group_size - 1u)) == 0u);
    const bool fast_vec = pow2_gs
        && ((k_dim & 7u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(wq) & 7u) == 0u);
    const uint gs_shift = fast_vec ? static_cast<uint>(__ffs(static_cast<int>(group_size)) - 1) : 0u;

    for (uint row = start + sgitg; row < end; row += 4u) {
        if (!tensa_mask_allows(allow_mask, row)) continue;
        const uchar* wr = wq + static_cast<ulong>(row) * static_cast<ulong>(k_dim);
        const bf16_t* sr = scales + static_cast<ulong>(row) * static_cast<ulong>(num_groups);
        const bf16_t* zr = zeros + static_cast<ulong>(row) * static_cast<ulong>(num_groups);
        float acc = 0.0f;
        if (fast_vec) {
            for (uint k = lane * 8u; k < k_dim; k += 256u) {
                const uint g = k >> gs_shift;
                const uint4 xr = __ldg(reinterpret_cast<const uint4*>(x + k));
                const float x0 = bf16_to_f32(xr.x & 0xffffu), x1 = bf16_to_f32(xr.x >> 16);
                const float x2 = bf16_to_f32(xr.y & 0xffffu), x3 = bf16_to_f32(xr.y >> 16);
                const float x4 = bf16_to_f32(xr.z & 0xffffu), x5 = bf16_to_f32(xr.z >> 16);
                const float x6 = bf16_to_f32(xr.w & 0xffffu), x7 = bf16_to_f32(xr.w >> 16);
                const float xsum = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
                const uint2 p = __ldg(reinterpret_cast<const uint2*>(wr + k));
                const float dot8 =
                    fmaf(x0, float(p.x & 0xffu),
                    fmaf(x1, float((p.x >> 8) & 0xffu),
                    fmaf(x2, float((p.x >> 16) & 0xffu),
                    fmaf(x3, float(p.x >> 24),
                    fmaf(x4, float(p.y & 0xffu),
                    fmaf(x5, float((p.y >> 8) & 0xffu),
                    fmaf(x6, float((p.y >> 16) & 0xffu),
                         x7 * float(p.y >> 24))))))));
                acc = fmaf(dot8, bf16_to_f32(__ldg(sr + g)), fmaf(xsum, bf16_to_f32(__ldg(zr + g)), acc));
            }
        } else {
            for (uint k = lane; k < k_dim; k += 32u) {
                const uint g = k / group_size;
                acc = fmaf(bf16_to_f32(__ldg(x + k)),
                           fmaf(float(__ldg(wr + k)), bf16_to_f32(__ldg(sr + g)), bf16_to_f32(__ldg(zr + g))),
                           acc);
            }
        }
        float total = simd_sum(acc);
        if (lane == 0u) {
            float rounded = bf16_to_f32(f32_to_bf16(total));
            if (rounded > best_v || (rounded == best_v && row < best_i)) {
                best_v = rounded;
                best_i = row;
            }
        }
    }
    tensa_tg_argmax_reduce_4(best_v, best_i, sgitg, lane, tgid, partial_vals, partial_idxs, tg_vals, tg_idxs);
}

TENSA_KERNEL_BOUNDS(128, 4) qmv_lm_head_argmax_4b_masked(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uchar* wq,
    const bf16_t* scales,
    const bf16_t* zeros,
    const uint* allow_mask,
    float* partial_vals,
    uint* partial_idxs,
    uint k_dim,
    uint n_dim,
    uint group_size,
    uint num_tgs
) {
    __shared__ alignas(16) bf16_t x_s[8192];
    __shared__ float tg_vals[4];
    __shared__ uint tg_idxs[4];
    const uint tgid = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    if (tgid >= num_tgs) return;

    const uint chunk = (n_dim + num_tgs - 1u) / num_tgs;
    const uint start = tgid * chunk;
    const uint end = min(start + chunk, n_dim);

    // Quick whole-CTA skip: if no bit in [start, end) is set, exit with 0 weight & 0 x_s traffic!
    __shared__ uint any_allowed;
    if (tid == 0u) any_allowed = 0u;
    __syncthreads();
    const uint w_begin = start >> 5;
    const uint w_end = (end + 31u) >> 5;
    uint local_any = 0u;
    for (uint wi = w_begin + tid; wi < w_end; wi += 128u) {
        uint word = __ldg(allow_mask + wi);
        if (wi == w_begin && (start & 31u) != 0u) word &= (~0u << (start & 31u));
        if (wi + 1u == w_end && (end & 31u) != 0u) word &= ((1u << (end & 31u)) - 1u);
        local_any |= word;
    }
    if (local_any != 0u) atomicOr(&any_allowed, 1u);
    __syncthreads();
    if (any_allowed == 0u) {
        if (tid == 0u) {
            partial_vals[tgid] = -INFINITY;
            partial_idxs[tgid] = 0xffffffffu;
        }
        return;
    }

    const bool use_smem = (k_dim <= 8192u);
    if (use_smem) {
        for (uint i = tid; i < k_dim; i += 128u) {
            x_s[i] = __ldg(x + i);
        }
        __syncthreads();
    }
    const bf16_t* x_src = use_smem ? x_s : x;

    const uint num_groups = k_dim / group_size;
    const uint packed_cols = k_dim >> 1;
    float best_v = -INFINITY;
    uint best_i = 0xffffffffu;
    const bool pow2_gs = (group_size >= 16u) && ((group_size & (group_size - 1u)) == 0u);
    const bool fast_vec32 = pow2_gs
        && (group_size >= 64u)
        && ((k_dim & 31u) == 0u)
        && ((reinterpret_cast<size_t>(x_src) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(wq) & 15u) == 0u);
    const uint gs_shift = fast_vec32 ? static_cast<uint>(__ffs(static_cast<int>(group_size)) - 1) : 0u;

    for (uint row = start + sgitg; row < end; row += 4u) {
        if (!tensa_mask_allows(allow_mask, row)) continue;
        const uchar* wr = wq + static_cast<ulong>(row) * static_cast<ulong>(packed_cols);
        const bf16_t* sr = scales + static_cast<ulong>(row) * static_cast<ulong>(num_groups);
        const bf16_t* zr = zeros + static_cast<ulong>(row) * static_cast<ulong>(num_groups);
        float acc = 0.0f;
        if (fast_vec32) {
            for (uint k = lane * 32u; k < k_dim; k += 1024u) {
                const uint g = k >> gs_shift;
                const uint4 pk = __ldg(reinterpret_cast<const uint4*>(wr + (k >> 1)));
                const uint4* xv = reinterpret_cast<const uint4*>(x_src + k);
                auto dot8 = [](uint p, uint4 x4) -> float {
                    return fmaf(bf16_to_f32(x4.x & 0xffffu), float(p & 0xFu),
                           fmaf(bf16_to_f32(x4.x >> 16),     float((p >> 4) & 0xFu),
                           fmaf(bf16_to_f32(x4.y & 0xffffu), float((p >> 8) & 0xFu),
                           fmaf(bf16_to_f32(x4.y >> 16),     float((p >> 12) & 0xFu),
                           fmaf(bf16_to_f32(x4.z & 0xffffu), float((p >> 16) & 0xFu),
                           fmaf(bf16_to_f32(x4.z >> 16),     float((p >> 20) & 0xFu),
                           fmaf(bf16_to_f32(x4.w & 0xffffu), float((p >> 24) & 0xFu),
                                bf16_to_f32(x4.w >> 16) * float(p >> 28))))))));
                };
                auto sum8 = [](uint4 x4) -> float {
                    return ((bf16_to_f32(x4.x & 0xffffu) + bf16_to_f32(x4.x >> 16))
                          + (bf16_to_f32(x4.y & 0xffffu) + bf16_to_f32(x4.y >> 16)))
                         + ((bf16_to_f32(x4.z & 0xffffu) + bf16_to_f32(x4.z >> 16))
                          + (bf16_to_f32(x4.w & 0xffffu) + bf16_to_f32(x4.w >> 16)));
                };
                const uint4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
                const float d32 = (dot8(pk.x, x0) + dot8(pk.y, x1)) + (dot8(pk.z, x2) + dot8(pk.w, x3));
                const float s32 = (sum8(x0) + sum8(x1)) + (sum8(x2) + sum8(x3));
                acc = fmaf(d32, bf16_to_f32(__ldg(sr + g)), fmaf(s32, bf16_to_f32(__ldg(zr + g)), acc));
            }
        } else {
            for (uint k = lane * 2u; k < k_dim; k += 64u) {
                const uint g = k / group_size;
                const uchar byte = __ldg(wr + (k >> 1));
                const float sc = bf16_to_f32(__ldg(sr + g));
                const float zr_v = bf16_to_f32(__ldg(zr + g));
                acc = fmaf(bf16_to_f32(x_src[k]), fmaf(float(byte & 0xFu), sc, zr_v), acc);
                acc = fmaf(bf16_to_f32(x_src[k + 1u]), fmaf(float(byte >> 4), sc, zr_v), acc);
            }
        }
        float total = simd_sum(acc);
        if (lane == 0u) {
            float rounded = bf16_to_f32(f32_to_bf16(total));
            if (rounded > best_v || (rounded == best_v && row < best_i)) {
                best_v = rounded;
                best_i = row;
            }
        }
    }
    tensa_tg_argmax_reduce_4(best_v, best_i, sgitg, lane, tgid, partial_vals, partial_idxs, tg_vals, tg_idxs);
}

// ============================================================================
// Unified SM80+ Marlin Affine Q4 & Q8 Tile-Repacked GEMV / Tensor Core GEMM
//
// Layout produced by `repack_affine_marlin_2d` (`crates/ops/src/quant_ops.rs`):
// - `WMarlin` Q4: `[N_pad/16, K_pad/64, 32] x uint4` (512B sequential bursts/warp)
// - `WMarlin` Q8: `[N_pad/16, K_pad/64, 2, 32] x uint4` (1024B sequential bursts/warp)
// - `SbMarlin`:   `[N_pad/16, K_pad/64, 8] x uint4` (per-gid packed BF16 `(scale, bias)`)
// ============================================================================
struct MarlinAffineParams {
    uint m_dim;
    uint n_dim;
    uint k_dim;
    uint n_pad;
    uint k_pad;
    uint bits;
    uint group_size;
    uint pad0;
};

namespace tensa_marlin_affine {

struct Q8DequantScale {
    float sc;
    float zr_adj;
};

__device__ __forceinline__ Q8DequantScale make_q8_scale(uint sb_word) {
    Q8DequantScale out;
    out.sc = bf16_to_f32(static_cast<ushort>(sb_word & 0xFFFFu));
    out.zr_adj = fmaf(-256.0f, out.sc, bf16_to_f32(static_cast<ushort>(sb_word >> 16)));
    return out;
}

__device__ __forceinline__ uint dequant_q8_pair_to_bf16x2(uint pair16, Q8DequantScale s) {
    const float f0 = fmaf(__uint_as_float(0x43800000u | ((pair16 & 0xFFu) << 15)), s.sc, s.zr_adj);
    const float f1 = fmaf(__uint_as_float(0x43800000u | (((pair16 >> 8) & 0xFFu) << 15)), s.sc, s.zr_adj);
    return tensa_bf16_detail::pack_f32x2_bf16(f0, f1);
}

__device__ __forceinline__ float dot_q4_k32_vec(
    const bf16_t* x_row,
    uint k0,
    uint k_dim,
    uint tid4,
    uint packed_u32,
    uint sb_word
) {
    const float sc = bf16_to_f32(static_cast<ushort>(sb_word & 0xFFFFu));
    const float zr = bf16_to_f32(static_cast<ushort>(sb_word >> 16));
    float acc = 0.0f;
    if (k0 + 32u <= k_dim && ((reinterpret_cast<size_t>(x_row) & 3u) == 0u)) {
        const uint* x2 = reinterpret_cast<const uint*>(x_row + k0);
#pragma unroll
        for (uint sub = 0u; sub < 4u; ++sub) {
            const uint xv = __ldg(x2 + (sub << 2) + tid4);
            const uint b = (packed_u32 >> (sub << 3)) & 0xFFu;
            acc = fmaf(bf16_to_f32(static_cast<ushort>(xv & 0xFFFFu)), fmaf(static_cast<float>(b & 0xFu), sc, zr), acc);
            acc = fmaf(bf16_to_f32(static_cast<ushort>(xv >> 16)),      fmaf(static_cast<float>(b >> 4), sc, zr), acc);
        }
    } else {
#pragma unroll
        for (uint sub = 0u; sub < 4u; ++sub) {
            const uint ke = k0 + (sub << 3) + (tid4 << 1);
            const uint b = (packed_u32 >> (sub << 3)) & 0xFFu;
            if (ke < k_dim) {
                acc = fmaf(bf16_to_f32(__ldg(x_row + ke)), fmaf(static_cast<float>(b & 0xFu), sc, zr), acc);
            }
            if (ke + 1u < k_dim) {
                acc = fmaf(bf16_to_f32(__ldg(x_row + ke + 1u)), fmaf(static_cast<float>(b >> 4), sc, zr), acc);
            }
        }
    }
    return acc;
}

__device__ __forceinline__ float dot_q8_k32_vec(
    const bf16_t* x_row,
    uint k0,
    uint k_dim,
    uint tid4,
    uint w_sub0,
    uint w_sub1,
    uint sb_word
) {
    const float sc = bf16_to_f32(static_cast<ushort>(sb_word & 0xFFFFu));
    const float zr = bf16_to_f32(static_cast<ushort>(sb_word >> 16));
    const uint pairs[4] = {
        w_sub0 & 0xFFFFu, w_sub0 >> 16,
        w_sub1 & 0xFFFFu, w_sub1 >> 16
    };
    float acc = 0.0f;
    if (k0 + 32u <= k_dim && ((reinterpret_cast<size_t>(x_row) & 3u) == 0u)) {
        const uint* x2 = reinterpret_cast<const uint*>(x_row + k0);
#pragma unroll
        for (uint sub = 0u; sub < 4u; ++sub) {
            const uint xv = __ldg(x2 + (sub << 2) + tid4);
            const uint pr = pairs[sub];
            acc = fmaf(bf16_to_f32(static_cast<ushort>(xv & 0xFFFFu)), fmaf(static_cast<float>(pr & 0xFFu), sc, zr), acc);
            acc = fmaf(bf16_to_f32(static_cast<ushort>(xv >> 16)),      fmaf(static_cast<float>((pr >> 8) & 0xFFu), sc, zr), acc);
        }
    } else {
#pragma unroll
        for (uint sub = 0u; sub < 4u; ++sub) {
            const uint ke = k0 + (sub << 3) + (tid4 << 1);
            const uint pr = pairs[sub];
            if (ke < k_dim) {
                acc = fmaf(bf16_to_f32(__ldg(x_row + ke)), fmaf(static_cast<float>(pr & 0xFFu), sc, zr), acc);
            }
            if (ke + 1u < k_dim) {
                acc = fmaf(bf16_to_f32(__ldg(x_row + ke + 1u)), fmaf(static_cast<float>((pr >> 8) & 0xFFu), sc, zr), acc);
            }
        }
    }
    return acc;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void dequant_q4_u32_to_bf16x2_pair(
    uint q,
    tensa_bf16_detail::Q4DequantScale s,
    uint (&b_lo)[2],
    uint (&b_hi)[2]
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    b_lo[0] = tensa_bf16_detail::dequant_q4_byte_to_bf16x2(q & 0xFFu, s);
    b_lo[1] = tensa_bf16_detail::dequant_q4_byte_to_bf16x2((q >> 8) & 0xFFu, s);
    b_hi[0] = tensa_bf16_detail::dequant_q4_byte_to_bf16x2((q >> 16) & 0xFFu, s);
    b_hi[1] = tensa_bf16_detail::dequant_q4_byte_to_bf16x2((q >> 24) & 0xFFu, s);
#else
    b_lo[0] = tensa_f32x2_to_bf16x2(
        fmaf(__uint_as_float(0x41800000u | ((q & 0x0000000Fu) << 19)), s.sc, s.zr_adj),
        fmaf(__uint_as_float(0x41800000u | ((q & 0x000000F0u) << 15)), s.sc, s.zr_adj)
    );
    b_lo[1] = tensa_f32x2_to_bf16x2(
        fmaf(__uint_as_float(0x41800000u | ((q & 0x00000F00u) << 11)), s.sc, s.zr_adj),
        fmaf(__uint_as_float(0x41800000u | ((q & 0x0000F000u) << 7)),  s.sc, s.zr_adj)
    );
    b_hi[0] = tensa_f32x2_to_bf16x2(
        fmaf(__uint_as_float(0x41800000u | ((q & 0x000F0000u) << 3)),  s.sc, s.zr_adj),
        fmaf(__uint_as_float(0x41800000u | ((q >> 1) & 0x00780000u)),  s.sc, s.zr_adj)
    );
    b_hi[1] = tensa_f32x2_to_bf16x2(
        fmaf(__uint_as_float(0x41800000u | ((q >> 5) & 0x00780000u)),  s.sc, s.zr_adj),
        fmaf(__uint_as_float(0x41800000u | ((q >> 9) & 0x00780000u)),  s.sc, s.zr_adj)
    );
#endif
}

template <uint MI>
__device__ __forceinline__ void mma_q4_k64_n16(
    const uint4* sA_k0,
    const uint4* sA_k1,
    uint4 q,
    uint4 sb,
    uint warp_m_base,
    uint lane,
    bool gs_ge_64,
    float (&c)[MI][2][4]
) {
    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off = mat >> 1;

    auto mma_k16_preloaded = [&](const uint4* sA_k, uint col_base, uint (&a0)[4], const uint (&b0)[2], const uint (&b1)[2]) {
        uint a[2][4];
        a[0][0] = a0[0]; a[0][1] = a0[1]; a[0][2] = a0[2]; a[0][3] = a0[3];
#pragma unroll
        for (uint mi = 0u; mi < MI; ++mi) {
            if (mi + 1u < MI) {
                tensa_ldmatrix_x4(
                    a[(mi + 1u) & 1u],
                    sA_k + tensa_swizzle_c4(warp_m_base + (mi + 1u) * 16u + a_row_off, col_base + a_c4_off)
                );
            }
            tensa_mma_m16n8k16_bf16(c[mi][0], a[mi & 1u], b0, c[mi][0]);
            tensa_mma_m16n8k16_bf16(c[mi][1], a[mi & 1u], b1, c[mi][1]);
        }
    };

    auto mma_k32 = [&](const uint4* sA_k, uint q0, uint q1, tensa_bf16_detail::Q4DequantScale dq0, tensa_bf16_detail::Q4DequantScale dq1) {
        // Hoist ldmatrix.x4 for k16=0 BEFORE Q4 dequant so 28-cycle SMEM latency overlaps with ALU!
        uint a_first0[4];
        tensa_ldmatrix_x4(a_first0, sA_k + tensa_swizzle_c4(warp_m_base + a_row_off, a_c4_off));
        uint b0_0[2], b0_1[2], b1_0[2], b1_1[2];
        dequant_q4_u32_to_bf16x2_pair(q0, dq0, b0_0, b0_1);
        dequant_q4_u32_to_bf16x2_pair(q1, dq1, b1_0, b1_1);
        mma_k16_preloaded(sA_k, 0u, a_first0, b0_0, b1_0);

        uint a_first1[4];
        tensa_ldmatrix_x4(a_first1, sA_k + tensa_swizzle_c4(warp_m_base + a_row_off, 2u + a_c4_off));
        mma_k16_preloaded(sA_k, 2u, a_first1, b0_1, b1_1);
    };

    const tensa_bf16_detail::Q4DequantScale dq0_0 = tensa_bf16_detail::make_q4_dequant_scale(
        static_cast<ushort>(sb.x & 0xFFFFu), static_cast<ushort>(sb.x >> 16)
    );
    const tensa_bf16_detail::Q4DequantScale dq1_0 = tensa_bf16_detail::make_q4_dequant_scale(
        static_cast<ushort>(sb.z & 0xFFFFu), static_cast<ushort>(sb.z >> 16)
    );
    mma_k32(sA_k0, q.x, q.z, dq0_0, dq1_0);

    if (gs_ge_64) {
        mma_k32(sA_k1, q.y, q.w, dq0_0, dq1_0);
    } else {
        const tensa_bf16_detail::Q4DequantScale dq0_1 = tensa_bf16_detail::make_q4_dequant_scale(
            static_cast<ushort>(sb.y & 0xFFFFu), static_cast<ushort>(sb.y >> 16)
        );
        const tensa_bf16_detail::Q4DequantScale dq1_1 = tensa_bf16_detail::make_q4_dequant_scale(
            static_cast<ushort>(sb.w & 0xFFFFu), static_cast<ushort>(sb.w >> 16)
        );
        mma_k32(sA_k1, q.y, q.w, dq0_1, dq1_1);
    }
}

template <uint MI>
__device__ __forceinline__ void mma_q8_k64_n16(
    const uint4* sA_k0,
    const uint4* sA_k1,
    uint4 q0,
    uint4 q1,
    uint4 sb,
    uint warp_m_base,
    uint lane,
    bool gs_ge_64,
    float (&c)[MI][2][4]
) {
    const uint mat = lane >> 3;
    const uint lane8 = lane & 7u;
    const uint a_row_off = lane8 + ((mat & 1u) << 3);
    const uint a_c4_off = mat >> 1;

    auto mma_k16_preloaded = [&](const uint4* sA_k, uint col_base, uint (&a0)[4], const uint (&b0)[2], const uint (&b1)[2]) {
        uint a[2][4];
        a[0][0] = a0[0]; a[0][1] = a0[1]; a[0][2] = a0[2]; a[0][3] = a0[3];
#pragma unroll
        for (uint mi = 0u; mi < MI; ++mi) {
            if (mi + 1u < MI) {
                tensa_ldmatrix_x4(
                    a[(mi + 1u) & 1u],
                    sA_k + tensa_swizzle_c4(warp_m_base + (mi + 1u) * 16u + a_row_off, col_base + a_c4_off)
                );
            }
            tensa_mma_m16n8k16_bf16(c[mi][0], a[mi & 1u], b0, c[mi][0]);
            tensa_mma_m16n8k16_bf16(c[mi][1], a[mi & 1u], b1, c[mi][1]);
        }
    };

    auto mma_k32 = [&](const uint4* sA_k, uint4 qh, Q8DequantScale dq0, Q8DequantScale dq1) {
        uint a_first0[4];
        tensa_ldmatrix_x4(a_first0, sA_k + tensa_swizzle_c4(warp_m_base + a_row_off, a_c4_off));
        const uint b0_0[2] = {
            dequant_q8_pair_to_bf16x2(qh.x & 0xFFFFu, dq0),
            dequant_q8_pair_to_bf16x2(qh.x >> 16, dq0)
        };
        const uint b1_0[2] = {
            dequant_q8_pair_to_bf16x2(qh.z & 0xFFFFu, dq1),
            dequant_q8_pair_to_bf16x2(qh.z >> 16, dq1)
        };
        mma_k16_preloaded(sA_k, 0u, a_first0, b0_0, b1_0);

        uint a_first1[4];
        tensa_ldmatrix_x4(a_first1, sA_k + tensa_swizzle_c4(warp_m_base + a_row_off, 2u + a_c4_off));
        const uint b0_1[2] = {
            dequant_q8_pair_to_bf16x2(qh.y & 0xFFFFu, dq0),
            dequant_q8_pair_to_bf16x2(qh.y >> 16, dq0)
        };
        const uint b1_1[2] = {
            dequant_q8_pair_to_bf16x2(qh.w & 0xFFFFu, dq1),
            dequant_q8_pair_to_bf16x2(qh.w >> 16, dq1)
        };
        mma_k16_preloaded(sA_k, 2u, a_first1, b0_1, b1_1);
    };

    const Q8DequantScale dq0_0 = make_q8_scale(sb.x);
    const Q8DequantScale dq1_0 = make_q8_scale(sb.z);
    mma_k32(sA_k0, q0, dq0_0, dq1_0);
    if (gs_ge_64) {
        mma_k32(sA_k1, q1, dq0_0, dq1_0);
    } else {
        mma_k32(sA_k1, q1, make_q8_scale(sb.y), make_q8_scale(sb.w));
    }
}

__device__ __forceinline__ void store_bf16_pair_opt(
    bf16_t* Y,
    uint gr,
    uint gc0,
    uint n_dim,
    bool aligned_pairs,
    float v0,
    float v1
) {
    if (gc0 + 1u < n_dim) {
        bf16_t* dst = Y + static_cast<ulong>(gr) * n_dim + gc0;
        const uint packed = tensa_f32x2_to_bf16x2(v0, v1);
        if (aligned_pairs) {
            *reinterpret_cast<uint*>(dst) = packed;
        } else {
            dst[0] = static_cast<ushort>(packed & 0xFFFFu);
            dst[1] = static_cast<ushort>(packed >> 16);
        }
    } else if (gc0 < n_dim) {
        Y[static_cast<ulong>(gr) * n_dim + gc0] = f32_to_bf16(v0);
    }
}
#endif

// Zero-I2F magic-float helpers for `gemv_b1_impl`:
//   - Q4 nibble `n in 0..15`: `0x41800000 | (n << 19)` == `16.0f + float(n)`
//   - Q8 byte   `b in 0..255`: `0x43800000 | (b << 15)` == `256.0f + float(b)`
__device__ __forceinline__ void accum_q4_k64_fast(
    const bf16_t* X,
    uint k_base,
    uint tid4,
    uint4 q,
    uint4 sb,
    bool gs_ge_64,
    float& acc0,
    float& acc1
) {
    const uint* x2_0 = reinterpret_cast<const uint*>(X + k_base);
    const uint* x2_1 = reinterpret_cast<const uint*>(X + k_base + 32u);
    float d00 = 0.0f, d10 = 0.0f, xs0 = 0.0f;
    float d01 = 0.0f, d11 = 0.0f, xs1 = 0.0f;
#pragma unroll
    for (uint sub = 0u; sub < 4u; ++sub) {
        const uint xv0 = __ldg(x2_0 + (sub << 2) + tid4);
        const float a0 = bf16_to_f32(static_cast<ushort>(xv0 & 0xFFFFu));
        const float a1 = bf16_to_f32(static_cast<ushort>(xv0 >> 16));
        xs0 += a0 + a1;
        const uint b0 = (q.x >> (sub << 3)) & 0xFFu;
        const uint b1 = (q.z >> (sub << 3)) & 0xFFu;
        d00 = fmaf(a0, __uint_as_float(0x41800000u | ((b0 & 0x0Fu) << 19)),
              fmaf(a1, __uint_as_float(0x41800000u | ((b0 & 0xF0u) << 15)), d00));
        d10 = fmaf(a0, __uint_as_float(0x41800000u | ((b1 & 0x0Fu) << 19)),
              fmaf(a1, __uint_as_float(0x41800000u | ((b1 & 0xF0u) << 15)), d10));

        const uint xv1 = __ldg(x2_1 + (sub << 2) + tid4);
        const float c0 = bf16_to_f32(static_cast<ushort>(xv1 & 0xFFFFu));
        const float c1 = bf16_to_f32(static_cast<ushort>(xv1 >> 16));
        xs1 += c0 + c1;
        const uint e0 = (q.y >> (sub << 3)) & 0xFFu;
        const uint e1 = (q.w >> (sub << 3)) & 0xFFu;
        d01 = fmaf(c0, __uint_as_float(0x41800000u | ((e0 & 0x0Fu) << 19)),
              fmaf(c1, __uint_as_float(0x41800000u | ((e0 & 0xF0u) << 15)), d01));
        d11 = fmaf(c0, __uint_as_float(0x41800000u | ((e1 & 0x0Fu) << 19)),
              fmaf(c1, __uint_as_float(0x41800000u | ((e1 & 0xF0u) << 15)), d11));
    }
    const float sc00 = bf16_to_f32(static_cast<ushort>(sb.x & 0xFFFFu));
    const float sc10 = bf16_to_f32(static_cast<ushort>(sb.z & 0xFFFFu));
    if (gs_ge_64) {
        const float xs = xs0 + xs1;
        acc0 = fmaf(d00 + d01, sc00, fmaf(xs, fmaf(-16.0f, sc00, bf16_to_f32(static_cast<ushort>(sb.x >> 16))), acc0));
        acc1 = fmaf(d10 + d11, sc10, fmaf(xs, fmaf(-16.0f, sc10, bf16_to_f32(static_cast<ushort>(sb.z >> 16))), acc1));
    } else {
        const float sc01 = bf16_to_f32(static_cast<ushort>(sb.y & 0xFFFFu));
        const float sc11 = bf16_to_f32(static_cast<ushort>(sb.w & 0xFFFFu));
        acc0 = fmaf(d00, sc00, fmaf(xs0, fmaf(-16.0f, sc00, bf16_to_f32(static_cast<ushort>(sb.x >> 16))), acc0));
        acc0 = fmaf(d01, sc01, fmaf(xs1, fmaf(-16.0f, sc01, bf16_to_f32(static_cast<ushort>(sb.y >> 16))), acc0));
        acc1 = fmaf(d10, sc10, fmaf(xs0, fmaf(-16.0f, sc10, bf16_to_f32(static_cast<ushort>(sb.z >> 16))), acc1));
        acc1 = fmaf(d11, sc11, fmaf(xs1, fmaf(-16.0f, sc11, bf16_to_f32(static_cast<ushort>(sb.w >> 16))), acc1));
    }
}

__device__ __forceinline__ void accum_q8_k64_fast(
    const bf16_t* X,
    uint k_base,
    uint tid4,
    uint4 q0,
    uint4 q1,
    uint4 sb,
    bool gs_ge_64,
    float& acc0,
    float& acc1
) {
    const uint* x2_0 = reinterpret_cast<const uint*>(X + k_base);
    const uint* x2_1 = reinterpret_cast<const uint*>(X + k_base + 32u);
    const uint p00[4] = { q0.x & 0xFFFFu, q0.x >> 16, q0.y & 0xFFFFu, q0.y >> 16 };
    const uint p10[4] = { q0.z & 0xFFFFu, q0.z >> 16, q0.w & 0xFFFFu, q0.w >> 16 };
    const uint p01[4] = { q1.x & 0xFFFFu, q1.x >> 16, q1.y & 0xFFFFu, q1.y >> 16 };
    const uint p11[4] = { q1.z & 0xFFFFu, q1.z >> 16, q1.w & 0xFFFFu, q1.w >> 16 };
    float d00 = 0.0f, d10 = 0.0f, xs0 = 0.0f;
    float d01 = 0.0f, d11 = 0.0f, xs1 = 0.0f;
#pragma unroll
    for (uint sub = 0u; sub < 4u; ++sub) {
        const uint xv0 = __ldg(x2_0 + (sub << 2) + tid4);
        const float a0 = bf16_to_f32(static_cast<ushort>(xv0 & 0xFFFFu));
        const float a1 = bf16_to_f32(static_cast<ushort>(xv0 >> 16));
        xs0 += a0 + a1;
        d00 = fmaf(a0, __uint_as_float(0x43800000u | ((p00[sub] & 0xFFu) << 15)),
              fmaf(a1, __uint_as_float(0x43800000u | ((p00[sub] & 0xFF00u) << 7)), d00));
        d10 = fmaf(a0, __uint_as_float(0x43800000u | ((p10[sub] & 0xFFu) << 15)),
              fmaf(a1, __uint_as_float(0x43800000u | ((p10[sub] & 0xFF00u) << 7)), d10));

        const uint xv1 = __ldg(x2_1 + (sub << 2) + tid4);
        const float c0 = bf16_to_f32(static_cast<ushort>(xv1 & 0xFFFFu));
        const float c1 = bf16_to_f32(static_cast<ushort>(xv1 >> 16));
        xs1 += c0 + c1;
        d01 = fmaf(c0, __uint_as_float(0x43800000u | ((p01[sub] & 0xFFu) << 15)),
              fmaf(c1, __uint_as_float(0x43800000u | ((p01[sub] & 0xFF00u) << 7)), d01));
        d11 = fmaf(c0, __uint_as_float(0x43800000u | ((p11[sub] & 0xFFu) << 15)),
              fmaf(c1, __uint_as_float(0x43800000u | ((p11[sub] & 0xFF00u) << 7)), d11));
    }
    const float sc00 = bf16_to_f32(static_cast<ushort>(sb.x & 0xFFFFu));
    const float sc10 = bf16_to_f32(static_cast<ushort>(sb.z & 0xFFFFu));
    if (gs_ge_64) {
        const float xs = xs0 + xs1;
        acc0 = fmaf(d00 + d01, sc00, fmaf(xs, fmaf(-256.0f, sc00, bf16_to_f32(static_cast<ushort>(sb.x >> 16))), acc0));
        acc1 = fmaf(d10 + d11, sc10, fmaf(xs, fmaf(-256.0f, sc10, bf16_to_f32(static_cast<ushort>(sb.z >> 16))), acc1));
    } else {
        const float sc01 = bf16_to_f32(static_cast<ushort>(sb.y & 0xFFFFu));
        const float sc11 = bf16_to_f32(static_cast<ushort>(sb.w & 0xFFFFu));
        acc0 = fmaf(d00, sc00, fmaf(xs0, fmaf(-256.0f, sc00, bf16_to_f32(static_cast<ushort>(sb.x >> 16))), acc0));
        acc0 = fmaf(d01, sc01, fmaf(xs1, fmaf(-256.0f, sc01, bf16_to_f32(static_cast<ushort>(sb.y >> 16))), acc0));
        acc1 = fmaf(d10, sc10, fmaf(xs0, fmaf(-256.0f, sc10, bf16_to_f32(static_cast<ushort>(sb.z >> 16))), acc1));
        acc1 = fmaf(d11, sc11, fmaf(xs1, fmaf(-256.0f, sc11, bf16_to_f32(static_cast<ushort>(sb.w >> 16))), acc1));
    }
}

// 8-warp (256-thread) high-MLP Marlin Q4/Q8 GEMV for M=1:
// 2x K-unrolled software prefetch + zero-I2F magic-float dot + gs>=64 merged epilogue +
// 8-warp shared reduction (doubles outstanding HBM requests on 2688x2688 & 4096x4096).
// Grid: (N_pad / 16, 1, 1), Block: (256, 1, 1).
template <bool IS_Q8>
__device__ __forceinline__ void gemv_b1_impl(
    const bf16_t* X,
    const uint4* WMarlin,
    const uint4* SbMarlin,
    bf16_t* Y,
    MarlinAffineParams p,
    uint3 tgid
) {
    const uint nt = tgid.x;
    const uint num_nt = p.n_pad >> 4;
    const uint num_kt = p.k_pad >> 6;
    if (nt >= num_nt || p.m_dim == 0u) return;

    const uint tid = threadIdx.x;
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const bool x_vec = ((reinterpret_cast<size_t>(X) & 3u) == 0u);
    const bool gs_ge_64 = (p.group_size >= 64u);
    const ulong tile_row_base = static_cast<ulong>(nt) * num_kt;

    uint kt = warp_id;
    for (; kt + 8u < num_kt; kt += 16u) {
        const ulong t0 = tile_row_base + kt;
        const ulong t1 = t0 + 8ull;
        const uint4 sb_a = __ldg(SbMarlin + t0 * 8ull + gid);
        const uint4 sb_b = __ldg(SbMarlin + t1 * 8ull + gid);
        const uint k_a = kt << 6;
        const uint k_b = (kt + 8u) << 6;
        if constexpr (!IS_Q8) {
            const uint4 q_a = __ldg(WMarlin + t0 * 32ull + lane);
            const uint4 q_b = __ldg(WMarlin + t1 * 32ull + lane);
            if (x_vec && k_b + 64u <= p.k_dim) {
                accum_q4_k64_fast(X, k_a, tid4, q_a, sb_a, gs_ge_64, acc0, acc1);
                accum_q4_k64_fast(X, k_b, tid4, q_b, sb_b, gs_ge_64, acc0, acc1);
            } else {
                acc0 += dot_q4_k32_vec(X, k_a, p.k_dim, tid4, q_a.x, sb_a.x);
                acc0 += dot_q4_k32_vec(X, k_a + 32u, p.k_dim, tid4, q_a.y, sb_a.y);
                acc1 += dot_q4_k32_vec(X, k_a, p.k_dim, tid4, q_a.z, sb_a.z);
                acc1 += dot_q4_k32_vec(X, k_a + 32u, p.k_dim, tid4, q_a.w, sb_a.w);
                acc0 += dot_q4_k32_vec(X, k_b, p.k_dim, tid4, q_b.x, sb_b.x);
                acc0 += dot_q4_k32_vec(X, k_b + 32u, p.k_dim, tid4, q_b.y, sb_b.y);
                acc1 += dot_q4_k32_vec(X, k_b, p.k_dim, tid4, q_b.z, sb_b.z);
                acc1 += dot_q4_k32_vec(X, k_b + 32u, p.k_dim, tid4, q_b.w, sb_b.w);
            }
        } else {
            const uint4 q0_a = __ldg(WMarlin + (t0 * 2ull) * 32ull + lane);
            const uint4 q1_a = __ldg(WMarlin + (t0 * 2ull + 1ull) * 32ull + lane);
            const uint4 q0_b = __ldg(WMarlin + (t1 * 2ull) * 32ull + lane);
            const uint4 q1_b = __ldg(WMarlin + (t1 * 2ull + 1ull) * 32ull + lane);
            if (x_vec && k_b + 64u <= p.k_dim) {
                accum_q8_k64_fast(X, k_a, tid4, q0_a, q1_a, sb_a, gs_ge_64, acc0, acc1);
                accum_q8_k64_fast(X, k_b, tid4, q0_b, q1_b, sb_b, gs_ge_64, acc0, acc1);
            } else {
                acc0 += dot_q8_k32_vec(X, k_a, p.k_dim, tid4, q0_a.x, q0_a.y, sb_a.x);
                acc0 += dot_q8_k32_vec(X, k_a + 32u, p.k_dim, tid4, q1_a.x, q1_a.y, sb_a.y);
                acc1 += dot_q8_k32_vec(X, k_a, p.k_dim, tid4, q0_a.z, q0_a.w, sb_a.z);
                acc1 += dot_q8_k32_vec(X, k_a + 32u, p.k_dim, tid4, q1_a.z, q1_a.w, sb_a.w);
                acc0 += dot_q8_k32_vec(X, k_b, p.k_dim, tid4, q0_b.x, q0_b.y, sb_b.x);
                acc0 += dot_q8_k32_vec(X, k_b + 32u, p.k_dim, tid4, q1_b.x, q1_b.y, sb_b.y);
                acc1 += dot_q8_k32_vec(X, k_b, p.k_dim, tid4, q0_b.z, q0_b.w, sb_b.z);
                acc1 += dot_q8_k32_vec(X, k_b + 32u, p.k_dim, tid4, q1_b.z, q1_b.w, sb_b.w);
            }
        }
    }
    if (kt < num_kt) {
        const ulong t0 = tile_row_base + kt;
        const uint4 sb = __ldg(SbMarlin + t0 * 8ull + gid);
        const uint k_base = kt << 6;
        if constexpr (!IS_Q8) {
            const uint4 q = __ldg(WMarlin + t0 * 32ull + lane);
            if (x_vec && k_base + 64u <= p.k_dim) {
                accum_q4_k64_fast(X, k_base, tid4, q, sb, gs_ge_64, acc0, acc1);
            } else {
                acc0 += dot_q4_k32_vec(X, k_base, p.k_dim, tid4, q.x, sb.x);
                acc0 += dot_q4_k32_vec(X, k_base + 32u, p.k_dim, tid4, q.y, sb.y);
                acc1 += dot_q4_k32_vec(X, k_base, p.k_dim, tid4, q.z, sb.z);
                acc1 += dot_q4_k32_vec(X, k_base + 32u, p.k_dim, tid4, q.w, sb.w);
            }
        } else {
            const uint4 q0 = __ldg(WMarlin + (t0 * 2ull) * 32ull + lane);
            const uint4 q1 = __ldg(WMarlin + (t0 * 2ull + 1ull) * 32ull + lane);
            if (x_vec && k_base + 64u <= p.k_dim) {
                accum_q8_k64_fast(X, k_base, tid4, q0, q1, sb, gs_ge_64, acc0, acc1);
            } else {
                acc0 += dot_q8_k32_vec(X, k_base, p.k_dim, tid4, q0.x, q0.y, sb.x);
                acc0 += dot_q8_k32_vec(X, k_base + 32u, p.k_dim, tid4, q1.x, q1.y, sb.y);
                acc1 += dot_q8_k32_vec(X, k_base, p.k_dim, tid4, q0.z, q0.w, sb.z);
                acc1 += dot_q8_k32_vec(X, k_base + 32u, p.k_dim, tid4, q1.z, q1.w, sb.w);
            }
        }
    }

    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);

    __shared__ float sRed[8][16];
    if (tid4 == 0u) {
        sRed[warp_id][gid] = acc0;
        sRed[warp_id][gid + 8u] = acc1;
    }
    __syncthreads();

    if (tid < 16u) {
        const uint r = (nt << 4) + tid;
        if (r < p.n_dim) {
            float sum = ((sRed[0][tid] + sRed[1][tid]) + (sRed[2][tid] + sRed[3][tid]))
                      + ((sRed[4][tid] + sRed[5][tid]) + (sRed[6][tid] + sRed[7][tid]));
            Y[r] = f32_to_bf16(sum);
        }
    }
}

// High-occupancy 1xN Marlin TC GEMM with 3-stage `cp.async` pipeline, L2 CTA swizzling,
// 1 N-tile/warp (cuts accumulator & prefetch register pressure in half, zero register spills,
// zero `sB` SMEM, single `ldmatrix` pass over `sA`), and vectorized `bf16x2` stores:
//   - 32x64  (4 warps = 128 threads, MI=2, 16 acc regs, 12 KiB SMEM)
//   - 64x64  (4 warps = 128 threads, MI=4, 32 acc regs, 24 KiB SMEM — eliminates wide-N wave cliff)
//   - 64x128 (8 warps = 256 threads, MI=4, 32 acc regs, 24 KiB SMEM)
template <bool IS_Q8, uint BM, uint BN, uint WARPS_N, uint MI>
__device__ __forceinline__ void gemm_tc_1xN_impl(
    const bf16_t* X,
    const uint4* WMarlin,
    const uint4* SbMarlin,
    bf16_t* Y,
    MarlinAffineParams p,
    uint3 tgid
) {
    const uint num_m = (p.m_dim + BM - 1u) / BM;
    const uint num_n = (p.n_dim + BN - 1u) / BN;
    const uint num_kt = p.k_pad >> 6;
    if (tgid.y >= num_m || tgid.x >= num_n || num_kt == 0u) return;

    constexpr uint GROUP_M = 8u;
    const uint linear = tgid.y * num_n + tgid.x;
    const uint group_ctas = GROUP_M * num_n;
    const uint group_id = linear / group_ctas;
    const uint first_m = group_id * GROUP_M;
    const uint group_m = min(num_m - first_m, GROUP_M);
    const uint in_group = linear - group_id * group_ctas;
    const uint row0 = (first_m + (in_group % group_m)) * BM;
    const uint col0 = (in_group / group_m) * BN;

    const uint tid = threadIdx.x;
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint num_nt = p.n_pad >> 4;
    const uint nt = (col0 >> 4) + warp_id;
    const bool nt_ok = (nt < num_nt);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint THREADS = WARPS_N * 32u;
    const bool x_vec = ((p.k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(X) & 15u) == 0u);
    const bool gs_ge_64 = (p.group_size >= 64u);

    float c[MI][2][4];
#pragma unroll
    for (uint mi = 0u; mi < MI; ++mi) {
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            c[mi][ni][0] = 0.0f; c[mi][ni][1] = 0.0f;
            c[mi][ni][2] = 0.0f; c[mi][ni][3] = 0.0f;
        }
    }

    __shared__ uint4 sA[3][2][BM * 4u];
    auto load_a = [&](uint kt, uint st) {
        const uint k0 = kt << 6;
#pragma unroll
        for (uint e = tid; e < BM * 8u; e += THREADS) {
            const uint ar = e >> 3;
            const uint ac8 = e & 7u;
            const uint a_kh = ac8 >> 2;
            const uint a_c4 = ac8 & 3u;
            const uint a_off = ac8 << 3;
            const uint gr = row0 + ar;
            const bool r_ok = (gr < p.m_dim);
            const bf16_t* x_row = X + static_cast<ulong>(r_ok ? gr : 0u) * p.k_dim;
            const uint sw = tensa_swizzle_c4(ar, a_c4);
            if (x_vec) {
                tensa_cp_async_16_z(
                    sA[st][a_kh] + sw,
                    x_row + ((k0 + a_off < p.k_dim) ? (k0 + a_off) : 0u),
                    r_ok && (k0 + a_off < p.k_dim)
                );
            } else {
                tensa_bf16_detail::load_bf16_row_scalar_to_u4(
                    sA[st][a_kh] + sw, x_row, k0 + a_off, p.k_dim, r_ok
                );
            }
        }
    };

    load_a(0u, 0u);
    tensa_cp_async_commit();
    if (num_kt > 1u) {
        load_a(1u, 1u);
    }
    tensa_cp_async_commit();

    uint4 cur_sb = make_uint4(0u, 0u, 0u, 0u);
    uint4 cur_q0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 cur_q1 = make_uint4(0u, 0u, 0u, 0u);
    const ulong nt_base_tile = static_cast<ulong>(nt) * num_kt;
    if (nt_ok) {
        cur_sb = __ldg(SbMarlin + nt_base_tile * 8ull + gid);
        if constexpr (!IS_Q8) {
            cur_q0 = __ldg(WMarlin + nt_base_tile * 32ull + lane);
        } else {
            cur_q0 = __ldg(WMarlin + (nt_base_tile * 2ull) * 32ull + lane);
            cur_q1 = __ldg(WMarlin + (nt_base_tile * 2ull + 1ull) * 32ull + lane);
        }
    }
    tensa_cp_async_wait<1>();
    __syncthreads();

    uint st = 0u;
    for (uint kt = 0u; kt < num_kt; ++kt) {
        uint st2 = st + 2u;
        if (st2 >= 3u) st2 -= 3u;
        if (kt + 2u < num_kt) {
            load_a(kt + 2u, st2);
        }
        tensa_cp_async_commit();

        uint4 nxt_sb = make_uint4(0u, 0u, 0u, 0u);
        uint4 nxt_q0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 nxt_q1 = make_uint4(0u, 0u, 0u, 0u);
        if (kt + 1u < num_kt && nt_ok) {
            const ulong tile_idx = nt_base_tile + (kt + 1u);
            nxt_sb = __ldg(SbMarlin + tile_idx * 8ull + gid);
            if constexpr (!IS_Q8) {
                nxt_q0 = __ldg(WMarlin + tile_idx * 32ull + lane);
            } else {
                nxt_q0 = __ldg(WMarlin + (tile_idx * 2ull) * 32ull + lane);
                nxt_q1 = __ldg(WMarlin + (tile_idx * 2ull + 1ull) * 32ull + lane);
            }
        }

        if (nt_ok) {
            if constexpr (!IS_Q8) {
                mma_q4_k64_n16<MI>(sA[st][0], sA[st][1], cur_q0, cur_sb, 0u, lane, gs_ge_64, c);
            } else {
                mma_q8_k64_n16<MI>(sA[st][0], sA[st][1], cur_q0, cur_q1, cur_sb, 0u, lane, gs_ge_64, c);
            }
        }

        cur_sb = nxt_sb;
        cur_q0 = nxt_q0;
        if constexpr (IS_Q8) {
            cur_q1 = nxt_q1;
        }
        tensa_cp_async_wait<1>();
        __syncthreads();
        st = (st == 2u) ? 0u : (st + 1u);
    }

    if (nt_ok) {
        const bool aligned_pairs = ((p.n_dim & 1u) == 0u) && ((reinterpret_cast<size_t>(Y) & 3u) == 0u);
        const uint c0_base = nt << 4;
#pragma unroll
        for (uint mi = 0u; mi < MI; ++mi) {
            const uint gr0 = row0 + mi * 16u + gid;
            const uint gr1 = gr0 + 8u;
#pragma unroll
            for (uint ni = 0u; ni < 2u; ++ni) {
                const uint gc0 = c0_base + ni * 8u + tid4 * 2u;
                if (gr0 < p.m_dim) {
                    store_bf16_pair_opt(Y, gr0, gc0, p.n_dim, aligned_pairs, c[mi][ni][0], c[mi][ni][1]);
                }
                if (gr1 < p.m_dim) {
                    store_bf16_pair_opt(Y, gr1, gc0, p.n_dim, aligned_pairs, c[mi][ni][2], c[mi][ni][3]);
                }
            }
        }
    }
#else
    if (!nt_ok) return;
    for (uint mr = 0u; mr < BM; ++mr) {
        const uint gr = row0 + mr;
        if (gr >= p.m_dim) continue;
        const bf16_t* x_row = X + static_cast<ulong>(gr) * p.k_dim;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint kt = 0u; kt < num_kt; ++kt) {
            const ulong tile_idx = static_cast<ulong>(nt) * num_kt + kt;
            const uint4 sb = __ldg(SbMarlin + tile_idx * 8ull + gid);
            const uint k_base = kt << 6;
            if constexpr (!IS_Q8) {
                const uint4 q = __ldg(WMarlin + tile_idx * 32ull + lane);
                acc0 += dot_q4_k32_vec(x_row, k_base, p.k_dim, tid4, q.x, sb.x);
                acc0 += dot_q4_k32_vec(x_row, k_base + 32u, p.k_dim, tid4, q.y, sb.y);
                acc1 += dot_q4_k32_vec(x_row, k_base, p.k_dim, tid4, q.z, sb.z);
                acc1 += dot_q4_k32_vec(x_row, k_base + 32u, p.k_dim, tid4, q.w, sb.w);
            } else {
                const uint4 q0 = __ldg(WMarlin + (tile_idx * 2ull) * 32ull + lane);
                const uint4 q1 = __ldg(WMarlin + (tile_idx * 2ull + 1ull) * 32ull + lane);
                acc0 += dot_q8_k32_vec(x_row, k_base, p.k_dim, tid4, q0.x, q0.y, sb.x);
                acc0 += dot_q8_k32_vec(x_row, k_base + 32u, p.k_dim, tid4, q1.x, q1.y, sb.y);
                acc1 += dot_q8_k32_vec(x_row, k_base, p.k_dim, tid4, q0.z, q0.w, sb.z);
                acc1 += dot_q8_k32_vec(x_row, k_base + 32u, p.k_dim, tid4, q1.z, q1.w, sb.w);
            }
        }
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
        acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
        acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
        if (tid4 == 0u) {
            const uint r0 = (nt << 4) + gid;
            const uint r1 = r0 + 8u;
            if (r0 < p.n_dim) Y[static_cast<ulong>(gr) * p.n_dim + r0] = f32_to_bf16(acc0);
            if (r1 < p.n_dim) Y[static_cast<ulong>(gr) * p.n_dim + r1] = f32_to_bf16(acc1);
        }
    }
#endif
}

// Small-M (2..=32) 16x32 Marlin TC GEMM with 2x2 (WARPS_N=2, WARPS_K=2) parallel K-warps and
// 3-stage `cp.async` pipeline (`wait<1>` keeps 2 stages in flight at all times).
template <bool IS_Q8>
__device__ __forceinline__ void gemm_m16_tc_impl(
    const bf16_t* X,
    const uint4* WMarlin,
    const uint4* SbMarlin,
    bf16_t* Y,
    MarlinAffineParams p,
    uint3 tgid
) {
    constexpr uint BM = 16u;
    constexpr uint BN = 32u;
    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    const uint num_kt = p.k_pad >> 6;
    if (row0 >= p.m_dim || col0 >= p.n_dim || num_kt == 0u) return;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint tid = threadIdx.x;
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;

    const uint wn = warp_id & 1u;
    const uint wk = warp_id >> 1;
    const bool x_vec = ((p.k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(X) & 15u) == 0u);
    const bool gs_ge_64 = (p.group_size >= 64u);

    float c[1][2][4];
#pragma unroll
    for (uint ni = 0u; ni < 2u; ++ni) {
        c[0][ni][0] = 0.0f; c[0][ni][1] = 0.0f;
        c[0][ni][2] = 0.0f; c[0][ni][3] = 0.0f;
    }

    const uint nt_base = (col0 >> 4) + wn;
    const uint num_nt = p.n_pad >> 4;
    const bool nt_ok = (nt_base < num_nt);
    const ulong nt_base_tile = static_cast<ulong>(nt_base) * num_kt;

    __shared__ uint4 sA2[3][2][2][BM * 4u];
    auto load_a_pair = [&](uint kt_pair, uint st) {
#pragma unroll
        for (uint sub_k = 0u; sub_k < 2u; ++sub_k) {
            const uint kt = kt_pair + sub_k;
            if (kt < num_kt) {
                const uint k0 = kt << 6;
                for (uint e = tid; e < BM * 8u; e += 128u) {
                    const uint ar = e >> 3;
                    const uint ac8 = e & 7u;
                    const uint a_kh = ac8 >> 2;
                    const uint a_c4 = ac8 & 3u;
                    const uint a_off = ac8 << 3;
                    const uint gr = row0 + ar;
                    const bool r_ok = (gr < p.m_dim);
                    const bf16_t* x_row = X + static_cast<ulong>(r_ok ? gr : 0u) * p.k_dim;
                    const uint sw = tensa_swizzle_c4(ar, a_c4);
                    if (x_vec) {
                        tensa_cp_async_16_z(
                            sA2[st][sub_k][a_kh] + sw,
                            x_row + ((k0 + a_off < p.k_dim) ? (k0 + a_off) : 0u),
                            r_ok && (k0 + a_off < p.k_dim)
                        );
                    } else {
                        tensa_bf16_detail::load_bf16_row_scalar_to_u4(
                            sA2[st][sub_k][a_kh] + sw, x_row, k0 + a_off, p.k_dim, r_ok
                        );
                    }
                }
            }
        }
    };

    load_a_pair(0u, 0u);
    tensa_cp_async_commit();
    if (2u < num_kt) {
        load_a_pair(2u, 1u);
    }
    tensa_cp_async_commit();

    uint4 cur_sb = make_uint4(0u, 0u, 0u, 0u);
    uint4 cur_q0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 cur_q1 = make_uint4(0u, 0u, 0u, 0u);
    if (wk < num_kt && nt_ok) {
        const ulong tile_idx = nt_base_tile + wk;
        cur_sb = __ldg(SbMarlin + tile_idx * 8ull + gid);
        if constexpr (!IS_Q8) {
            cur_q0 = __ldg(WMarlin + tile_idx * 32ull + lane);
        } else {
            cur_q0 = __ldg(WMarlin + (tile_idx * 2ull) * 32ull + lane);
            cur_q1 = __ldg(WMarlin + (tile_idx * 2ull + 1ull) * 32ull + lane);
        }
    }
    tensa_cp_async_wait<1>();
    __syncthreads();

    uint st = 0u;
    for (uint kt_pair = 0u; kt_pair < num_kt; kt_pair += 2u) {
        uint st2 = st + 2u;
        if (st2 >= 3u) st2 -= 3u;
        if (kt_pair + 4u < num_kt) {
            load_a_pair(kt_pair + 4u, st2);
        }
        tensa_cp_async_commit();

        uint4 nxt_sb = make_uint4(0u, 0u, 0u, 0u);
        uint4 nxt_q0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 nxt_q1 = make_uint4(0u, 0u, 0u, 0u);
        const uint kt_n = kt_pair + 2u + wk;
        if (kt_n < num_kt && nt_ok) {
            const ulong tile_idx = nt_base_tile + kt_n;
            nxt_sb = __ldg(SbMarlin + tile_idx * 8ull + gid);
            if constexpr (!IS_Q8) {
                nxt_q0 = __ldg(WMarlin + tile_idx * 32ull + lane);
            } else {
                nxt_q0 = __ldg(WMarlin + (tile_idx * 2ull) * 32ull + lane);
                nxt_q1 = __ldg(WMarlin + (tile_idx * 2ull + 1ull) * 32ull + lane);
            }
        }

        if (kt_pair + wk < num_kt && nt_ok) {
            if constexpr (!IS_Q8) {
                mma_q4_k64_n16<1u>(sA2[st][wk][0], sA2[st][wk][1], cur_q0, cur_sb, 0u, lane, gs_ge_64, c);
            } else {
                mma_q8_k64_n16<1u>(sA2[st][wk][0], sA2[st][wk][1], cur_q0, cur_q1, cur_sb, 0u, lane, gs_ge_64, c);
            }
        }

        cur_sb = nxt_sb;
        cur_q0 = nxt_q0;
        if constexpr (IS_Q8) {
            cur_q1 = nxt_q1;
        }
        tensa_cp_async_wait<1>();
        __syncthreads();
        st = (st == 2u) ? 0u : (st + 1u);
    }

    __shared__ float sRed[BM * BN];
    const uint n_local = wn * 16u;
    if (wk == 1u) {
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            const uint c0 = n_local + ni * 8u + tid4 * 2u;
            sRed[gid * BN + c0]            = c[0][ni][0];
            sRed[gid * BN + c0 + 1u]       = c[0][ni][1];
            sRed[(gid + 8u) * BN + c0]     = c[0][ni][2];
            sRed[(gid + 8u) * BN + c0 + 1u]= c[0][ni][3];
        }
    }
    __syncthreads();

    if (wk == 0u) {
        const bool aligned_pairs = ((p.n_dim & 1u) == 0u) && ((reinterpret_cast<size_t>(Y) & 3u) == 0u);
        const uint gr0 = row0 + gid;
        const uint gr1 = gr0 + 8u;
#pragma unroll
        for (uint ni = 0u; ni < 2u; ++ni) {
            const uint lc = n_local + ni * 8u + tid4 * 2u;
            const uint gc0 = col0 + lc;
            if (gr0 < p.m_dim) {
                store_bf16_pair_opt(
                    Y, gr0, gc0, p.n_dim, aligned_pairs,
                    c[0][ni][0] + sRed[gid * BN + lc],
                    c[0][ni][1] + sRed[gid * BN + lc + 1u]
                );
            }
            if (gr1 < p.m_dim) {
                store_bf16_pair_opt(
                    Y, gr1, gc0, p.n_dim, aligned_pairs,
                    c[0][ni][2] + sRed[(gid + 8u) * BN + lc],
                    c[0][ni][3] + sRed[(gid + 8u) * BN + lc + 1u]
                );
            }
        }
    }
#else
    const uint tid = threadIdx.x;
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint num_nt = p.n_pad >> 4;
    for (uint mr = 0u; mr < BM; ++mr) {
        const uint gr = row0 + mr;
        if (gr >= p.m_dim) continue;
        const bf16_t* x_row = X + static_cast<ulong>(gr) * p.k_dim;
        for (uint nt = (col0 >> 4) + warp_id; nt < ((col0 + BN) >> 4) && nt < num_nt; nt += 4u) {
            float acc0 = 0.0f, acc1 = 0.0f;
            for (uint kt = 0u; kt < num_kt; ++kt) {
                const ulong tile_idx = static_cast<ulong>(nt) * num_kt + kt;
                const uint4 sb = __ldg(SbMarlin + tile_idx * 8ull + gid);
                const uint k_base = kt << 6;
                if constexpr (!IS_Q8) {
                    const uint4 q = __ldg(WMarlin + tile_idx * 32ull + lane);
                    acc0 += dot_q4_k32_vec(x_row, k_base, p.k_dim, tid4, q.x, sb.x);
                    acc0 += dot_q4_k32_vec(x_row, k_base + 32u, p.k_dim, tid4, q.y, sb.y);
                    acc1 += dot_q4_k32_vec(x_row, k_base, p.k_dim, tid4, q.z, sb.z);
                    acc1 += dot_q4_k32_vec(x_row, k_base + 32u, p.k_dim, tid4, q.w, sb.w);
                } else {
                    const uint4 q0 = __ldg(WMarlin + (tile_idx * 2ull) * 32ull + lane);
                    const uint4 q1 = __ldg(WMarlin + (tile_idx * 2ull + 1ull) * 32ull + lane);
                    acc0 += dot_q8_k32_vec(x_row, k_base, p.k_dim, tid4, q0.x, q0.y, sb.x);
                    acc0 += dot_q8_k32_vec(x_row, k_base + 32u, p.k_dim, tid4, q1.x, q1.y, sb.y);
                    acc1 += dot_q8_k32_vec(x_row, k_base, p.k_dim, tid4, q0.z, q0.w, sb.z);
                    acc1 += dot_q8_k32_vec(x_row, k_base + 32u, p.k_dim, tid4, q1.z, q1.w, sb.w);
                }
            }
            acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
            acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
            acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
            acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
            if (tid4 == 0u) {
                const uint r0 = (nt << 4) + gid;
                const uint r1 = r0 + 8u;
                if (r0 < p.n_dim) Y[static_cast<ulong>(gr) * p.n_dim + r0] = f32_to_bf16(acc0);
                if (r1 < p.n_dim) Y[static_cast<ulong>(gr) * p.n_dim + r1] = f32_to_bf16(acc1);
            }
        }
    }
#endif
}

}  // namespace tensa_marlin_affine

TENSA_KERNEL_BOUNDS(256, 4) marlin_affine_q4_gemv_b1(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uint4* WMarlin, const uint4* SbMarlin, bf16_t* Y, MarlinAffineParams p
) {
    tensa_marlin_affine::gemv_b1_impl<false>(X, WMarlin, SbMarlin, Y, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(256, 4) marlin_affine_q8_gemv_b1(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uint4* WMarlin, const uint4* SbMarlin, bf16_t* Y, MarlinAffineParams p
) {
    tensa_marlin_affine::gemv_b1_impl<true>(X, WMarlin, SbMarlin, Y, p, threadgroup_position_in_grid());
}

TENSA_KERNEL_BOUNDS(128, 4) marlin_affine_q4_m16_tc(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uint4* WMarlin, const uint4* SbMarlin, bf16_t* Y, MarlinAffineParams p
) {
    tensa_marlin_affine::gemm_m16_tc_impl<false>(
        X, WMarlin, SbMarlin, Y, p, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 4) marlin_affine_q8_m16_tc(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uint4* WMarlin, const uint4* SbMarlin, bf16_t* Y, MarlinAffineParams p
) {
    tensa_marlin_affine::gemm_m16_tc_impl<true>(
        X, WMarlin, SbMarlin, Y, p, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 4) marlin_affine_q4_32x64_tc(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uint4* WMarlin, const uint4* SbMarlin, bf16_t* Y, MarlinAffineParams p
) {
    tensa_marlin_affine::gemm_tc_1xN_impl<false, 32u, 64u, 4u, 2u>(
        X, WMarlin, SbMarlin, Y, p, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 4) marlin_affine_q8_32x64_tc(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uint4* WMarlin, const uint4* SbMarlin, bf16_t* Y, MarlinAffineParams p
) {
    tensa_marlin_affine::gemm_tc_1xN_impl<true, 32u, 64u, 4u, 2u>(
        X, WMarlin, SbMarlin, Y, p, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 3) marlin_affine_q4_64x64_tc(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uint4* WMarlin, const uint4* SbMarlin, bf16_t* Y, MarlinAffineParams p
) {
    tensa_marlin_affine::gemm_tc_1xN_impl<false, 64u, 64u, 4u, 4u>(
        X, WMarlin, SbMarlin, Y, p, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(128, 3) marlin_affine_q8_64x64_tc(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uint4* WMarlin, const uint4* SbMarlin, bf16_t* Y, MarlinAffineParams p
) {
    tensa_marlin_affine::gemm_tc_1xN_impl<true, 64u, 64u, 4u, 4u>(
        X, WMarlin, SbMarlin, Y, p, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(256, 2) marlin_affine_q4_64x128_tc(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uint4* WMarlin, const uint4* SbMarlin, bf16_t* Y, MarlinAffineParams p
) {
    tensa_marlin_affine::gemm_tc_1xN_impl<false, 64u, 128u, 8u, 4u>(
        X, WMarlin, SbMarlin, Y, p, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL_BOUNDS(256, 2) marlin_affine_q8_64x128_tc(
    TENSA_GRID_PARAM,
    const bf16_t* X, const uint4* WMarlin, const uint4* SbMarlin, bf16_t* Y, MarlinAffineParams p
) {
    tensa_marlin_affine::gemm_tc_1xN_impl<true, 64u, 128u, 8u, 4u>(
        X, WMarlin, SbMarlin, Y, p, threadgroup_position_in_grid()
    );
}
