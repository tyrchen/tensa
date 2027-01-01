#include "common.cuh"

// ============================================================================
// LTX-2.5 Block-wise Regular Hadamard Transform (ConvRot) & INT8 / BF16 GEMM
// High-throughput SM80+ Tensor Core MMA (`mma.sync.m16n8k16`) + tiled fallback.
// ============================================================================

namespace ltx_linear_detail {

__device__ __forceinline__ void fwht_shared_inplace(
    float* buf,
    uint group_size,
    uint tid,
    uint tg_size
) {
    // Check if group_size is an exact power of 4 (4, 16, 64, 256, 1024).
    const bool is_pow4 = (group_size >= 4u)
        && ((group_size & (group_size - 1u)) == 0u)
        && ((group_size & 0x55555555u) != 0u);
    if (is_pow4) {
        const uint quad_g = group_size >> 2;
        for (uint stride = 1u; stride < group_size; stride <<= 2) {
            const uint mask = stride - 1u;
            for (uint p = tid; p < quad_g; p += tg_size) {
                const uint b_idx = p / stride;
                const uint off = p & mask;
                const uint i0 = (b_idx * (stride << 2)) + off;
                const uint i1 = i0 + stride;
                const uint i2 = i1 + stride;
                const uint i3 = i2 + stride;
                const float a = buf[i0];
                const float b = buf[i1];
                const float c = buf[i2];
                const float d = buf[i3];
                const float s = (a + b) + (c + d);
                buf[i0] = s - 2.0f * d;
                buf[i1] = s - 2.0f * c;
                buf[i2] = s - 2.0f * b;
                buf[i3] = s - 2.0f * a;
            }
            __syncthreads();
        }
    } else {
        const uint half_g = group_size >> 1;
        for (uint stride = 1u; stride < group_size; stride <<= 1) {
            const uint mask = stride - 1u;
            for (uint p = tid; p < half_g; p += tg_size) {
                const uint b_idx = p / stride;
                const uint off = p & mask;
                const uint i0 = (b_idx * (stride << 1)) + off;
                const uint i1 = i0 + stride;
                const float a = buf[i0];
                const float b = buf[i1];
                buf[i0] = a + b;
                buf[i1] = a - b;
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void load_bf16_8(
    ushort* dst,
    const bf16_t* src_base,
    uint gr,
    uint m_limit,
    uint k0,
    uint c,
    uint k_dim,
    bool full_k,
    bool vec_aligned
) {
    if (gr < m_limit) {
        const bf16_t* p = src_base + static_cast<ulong>(gr) * static_cast<ulong>(k_dim) + (k0 + c);
        if (full_k && vec_aligned) {
            *reinterpret_cast<uint4*>(dst) = __ldg(reinterpret_cast<const uint4*>(p));
        } else {
#pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                dst[i] = (k0 + c + i < k_dim) ? __ldg(p + i) : 0u;
            }
        }
    } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
}

// Note: Every signed 8-bit integer [-128, 127] converts to BF16 with ZERO rounding error
// (BF16 has an 8-bit significand including the implicit leading 1).
__device__ __forceinline__ void load_int8_8_as_bf16(
    ushort* dst,
    const signed char* w_base,
    uint gn,
    uint n_limit,
    uint k0,
    uint c,
    uint k_dim,
    bool full_k,
    bool vec_aligned
) {
    if (gn < n_limit) {
        const signed char* wp =
            w_base + static_cast<ulong>(gn) * static_cast<ulong>(k_dim) + (k0 + c);
        if (full_k && vec_aligned) {
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(wp));
            dst[0] = f32_to_bf16(float(static_cast<signed char>(raw.x & 0xffu)));
            dst[1] = f32_to_bf16(float(static_cast<signed char>((raw.x >> 8) & 0xffu)));
            dst[2] = f32_to_bf16(float(static_cast<signed char>((raw.x >> 16) & 0xffu)));
            dst[3] = f32_to_bf16(float(static_cast<signed char>(raw.x >> 24)));
            dst[4] = f32_to_bf16(float(static_cast<signed char>(raw.y & 0xffu)));
            dst[5] = f32_to_bf16(float(static_cast<signed char>((raw.y >> 8) & 0xffu)));
            dst[6] = f32_to_bf16(float(static_cast<signed char>((raw.y >> 16) & 0xffu)));
            dst[7] = f32_to_bf16(float(static_cast<signed char>(raw.y >> 24)));
        } else {
#pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                dst[i] = (k0 + c + i < k_dim)
                    ? f32_to_bf16(float(__ldg(wp + i)))
                    : 0u;
            }
        }
    } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_tile_32x32x32(
    const ushort* sA,
    const ushort* sB,
    uint stride_k,
    uint sg_m,
    uint sg_n,
    uint lane,
    float (&c0)[4],
    float (&c1)[4]
) {
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint a_r0 = sg_m * 16u + gid;
    const uint a_r1 = a_r0 + 8u;
    const uint b_r0 = sg_n * 16u + gid;
    const uint b_r1 = b_r0 + 8u;

#pragma unroll
    for (uint kk = 0u; kk < 32u; kk += 16u) {
        const uint k0 = kk + tid4 * 2u;
        const uint k1 = k0 + 8u;

        uint a[4];
        a[0] = tensa_pack_bf16x2(sA[a_r0 * stride_k + k0], sA[a_r0 * stride_k + k0 + 1u]);
        a[1] = tensa_pack_bf16x2(sA[a_r1 * stride_k + k0], sA[a_r1 * stride_k + k0 + 1u]);
        a[2] = tensa_pack_bf16x2(sA[a_r0 * stride_k + k1], sA[a_r0 * stride_k + k1 + 1u]);
        a[3] = tensa_pack_bf16x2(sA[a_r1 * stride_k + k1], sA[a_r1 * stride_k + k1 + 1u]);

        uint b0[2];
        b0[0] = tensa_pack_bf16x2(sB[b_r0 * stride_k + k0], sB[b_r0 * stride_k + k0 + 1u]);
        b0[1] = tensa_pack_bf16x2(sB[b_r0 * stride_k + k1], sB[b_r0 * stride_k + k1 + 1u]);
        tensa_mma_m16n8k16_bf16(c0, a, b0, c0);

        uint b1[2];
        b1[0] = tensa_pack_bf16x2(sB[b_r1 * stride_k + k0], sB[b_r1 * stride_k + k0 + 1u]);
        b1[1] = tensa_pack_bf16x2(sB[b_r1 * stride_k + k1], sB[b_r1 * stride_k + k1 + 1u]);
        tensa_mma_m16n8k16_bf16(c1, a, b1, c1);
    }
}
#endif

__device__ __forceinline__ void int8_gemm_32x32_impl(
    const bf16_t* x,
    const signed char* w,
    const float* scale,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias,
    uint3 tgid
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 32u;
    constexpr uint BK_PAD = 40u;

    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    const uint tid = thread_index_in_threadgroup();

    __shared__ ushort sA[BM * BK_PAD];
    __shared__ ushort sB[BN * BK_PAD];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint sg_m = sgitg >> 1;
    const uint sg_n = sgitg & 1u;
    float c0[4] = {0.f, 0.f, 0.f, 0.f};
    float c1[4] = {0.f, 0.f, 0.f, 0.f};
#else
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#endif

    const bool x_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(x) & 15u) == 0u);
    const bool w_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(w) & 7u) == 0u);

    const uint r = tid >> 2;
    const uint c = (tid & 3u) << 3;
    const uint gr = row0 + r;
    const uint gc = col0 + r;

    for (uint k0 = 0u; k0 < k_dim; k0 += BK) {
        const bool full_k = (k0 + BK <= k_dim);
        load_bf16_8(sA + r * BK_PAD + c, x, gr, m_dim, k0, c, k_dim, full_k, x_vec);
        load_int8_8_as_bf16(sB + r * BK_PAD + c, w, gc, n_dim, k0, c, k_dim, full_k, w_vec);
        __syncthreads();

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        mma_tile_32x32x32(sA, sB, BK_PAD, sg_m, sg_n, lane, c0, c1);
#else
        const uint r_base = (tid / 16u) * 4u;
        const uint c_base = (tid % 16u) * 2u;
#pragma unroll
        for (uint kk = 0u; kk < BK; ++kk) {
            const float b0 = bf16_to_f32(sB[(c_base + 0u) * BK_PAD + kk]);
            const float b1 = bf16_to_f32(sB[(c_base + 1u) * BK_PAD + kk]);
#pragma unroll
            for (uint dr = 0u; dr < 4u; ++dr) {
                const float av = bf16_to_f32(sA[(r_base + dr) * BK_PAD + kk]);
                acc[dr * 2u + 0u] = fmaf(av, b0, acc[dr * 2u + 0u]);
                acc[dr * 2u + 1u] = fmaf(av, b1, acc[dr * 2u + 1u]);
            }
        }
#endif
        __syncthreads();
    }

    auto write_elem = [&](uint rr, uint cc, float v) {
        if (rr < m_dim && cc < n_dim) {
            v *= __ldg(scale + cc);
            if (has_bias != 0u) {
                v += bf16_to_f32(__ldg(bias + cc));
            }
            y[static_cast<ulong>(rr) * static_cast<ulong>(n_dim) + static_cast<ulong>(cc)] =
                f32_to_bf16(v);
        }
    };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const uint r0 = row0 + sg_m * 16u + gid;
    const uint r1 = r0 + 8u;
    const uint c_base0 = col0 + sg_n * 16u + tid4 * 2u;
    const uint c_base1 = c_base0 + 8u;
    write_elem(r0, c_base0,      c0[0]);
    write_elem(r0, c_base0 + 1u, c0[1]);
    write_elem(r1, c_base0,      c0[2]);
    write_elem(r1, c_base0 + 1u, c0[3]);
    write_elem(r0, c_base1,      c1[0]);
    write_elem(r0, c_base1 + 1u, c1[1]);
    write_elem(r1, c_base1,      c1[2]);
    write_elem(r1, c_base1 + 1u, c1[3]);
#else
    const uint r_base = row0 + (tid / 16u) * 4u;
    const uint c_base = col0 + (tid % 16u) * 2u;
#pragma unroll
    for (uint dr = 0u; dr < 4u; ++dr) {
        write_elem(r_base + dr, c_base + 0u, acc[dr * 2u + 0u]);
        write_elem(r_base + dr, c_base + 1u, acc[dr * 2u + 1u]);
    }
#endif
}

__device__ __forceinline__ void int8_gemm_64x64_impl(
    const bf16_t* x,
    const signed char* w,
    const float* scale,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias,
    uint3 tgid
) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    constexpr uint BK_PAD = 40u;

    // 8-CTA M-group L2 cache swizzle (keeps both A and B tiles L2-resident across SMs on A100!)
    constexpr uint GROUP_M = 8u;
    const uint tiles_m = (m_dim + BM - 1u) / BM;
    const uint tiles_n = (n_dim + BN - 1u) / BN;
    const uint linear_id = tgid.y * tiles_n + tgid.x;
    const uint group_size_cta = GROUP_M * tiles_n;
    const uint group_id = linear_id / group_size_cta;
    const uint first_m = group_id * GROUP_M;
    const uint gm = (tiles_m - first_m < GROUP_M) ? (tiles_m - first_m) : GROUP_M;
    const uint in_group = linear_id - group_id * group_size_cta;
    const uint tile_m = first_m + (in_group % gm);
    const uint tile_n = in_group / gm;

    const uint row0 = tile_m * BM;
    const uint col0 = tile_n * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    const uint tid = thread_index_in_threadgroup();
    const bool x_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(x) & 15u) == 0u);
    const bool w_vec = ((k_dim & 7u) == 0u) && ((reinterpret_cast<size_t>(w) & 7u) == 0u);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    auto swizzle_c4 = [](uint r, uint c4) -> uint { return (r << 2) | (c4 ^ ((r >> 1) & 3u)); };
    __shared__ uint4 sA[3][BM * 4u];
    __shared__ uint4 sB[3][BN * 4u];

    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint warp_m_row = (sgitg >> 1) * 32u;
    const uint warp_n_row = (sgitg & 1u) * 32u;
    float c[2][4][4] = {{{0.f}}};

    const uint num_k = (k_dim + BK - 1u) / BK;
    if (num_k == 0u) return;

    const uint r0 = tid >> 2;
    const uint r1 = r0 + 32u;
    const uint c4 = tid & 3u;
    const uint c_off = c4 << 3;
    const uint sw_0 = swizzle_c4(r0, c4);
    const uint sw_1 = swizzle_c4(r1, c4);

    const uint gr0 = row0 + r0, gr1 = row0 + r1;
    const uint gc0 = col0 + r0, gc1 = col0 + r1;
    const bf16_t* x_row0 = x + static_cast<ulong>(min(gr0, m_dim - 1u)) * static_cast<ulong>(k_dim);
    const bf16_t* x_row1 = x + static_cast<ulong>(min(gr1, m_dim - 1u)) * static_cast<ulong>(k_dim);

    auto load_bf16_u4 = [&](uint4* dst, const bf16_t* rp, uint k_start, bool valid) {
        ushort tmp[8];
        if (valid) {
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) tmp[i] = (k_start + i < k_dim) ? __ldg(rp + k_start + i) : 0u;
        } else {
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) tmp[i] = 0u;
        }
        *dst = *reinterpret_cast<const uint4*>(tmp);
    };

    auto load_int8_u4 = [&](uint4* dst, const signed char* wp, uint row_g, uint k_start, bool full_k) {
        if (row_g >= n_dim) {
            *dst = make_uint4(0u, 0u, 0u, 0u);
            return;
        }
        const signed char* rp = wp + static_cast<ulong>(row_g) * static_cast<ulong>(k_dim) + k_start;
        if (full_k && w_vec) {
            const uint2 packed = __ldg(reinterpret_cast<const uint2*>(rp));
            const signed char* b = reinterpret_cast<const signed char*>(&packed);
            *dst = make_uint4(
                tensa_f32x2_to_bf16x2(float(b[0]), float(b[1])),
                tensa_f32x2_to_bf16x2(float(b[2]), float(b[3])),
                tensa_f32x2_to_bf16x2(float(b[4]), float(b[5])),
                tensa_f32x2_to_bf16x2(float(b[6]), float(b[7]))
            );
        } else {
            ushort tmp[8];
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                tmp[i] = (k_start + i < k_dim) ? f32_to_bf16(float(__ldg(rp + i))) : 0u;
            }
            *dst = *reinterpret_cast<const uint4*>(tmp);
        }
    };

    auto load_stage = [&](uint kt, uint st) {
        const uint k0 = kt * BK;
        const bool full_k = (k0 + BK <= k_dim);
        const bool k_ok = (k0 + c_off < k_dim);
        const uint safe_kc = k_ok ? (k0 + c_off) : 0u;
        if (x_vec) {
            tensa_cp_async_16_z(sA[st] + sw_0, x_row0 + safe_kc, (gr0 < m_dim) && k_ok);
            tensa_cp_async_16_z(sA[st] + sw_1, x_row1 + safe_kc, (gr1 < m_dim) && k_ok);
        } else {
            load_bf16_u4(sA[st] + sw_0, x_row0, k0 + c_off, gr0 < m_dim);
            load_bf16_u4(sA[st] + sw_1, x_row1, k0 + c_off, gr1 < m_dim);
        }
        load_int8_u4(sB[st] + sw_0, w, gc0, k0 + c_off, full_k);
        load_int8_u4(sB[st] + sw_1, w, gc1, k0 + c_off, full_k);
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
    const uint a_c4_off  = mat >> 1;
    const uint b_row_off = lane8 + ((mat >> 1) << 3);
    const uint b_c4_off  = mat & 1u;

    uint st = 0u;
    for (uint kt = 0u; kt < num_k; ++kt) {
        uint st2 = st + 2u;
        if (st2 >= 3u) st2 -= 3u;
        if (kt + 2u < num_k) load_stage(kt + 2u, st2);
        tensa_cp_async_commit();

#pragma unroll
        for (uint k_sub = 0u; k_sub < 2u; ++k_sub) {
            const uint c4_base = k_sub << 1;
            uint a_frag[2][4];
            tensa_ldmatrix_x4(a_frag[0], sA[st] + swizzle_c4(warp_m_row + 0u  + a_row_off, c4_base + a_c4_off));
            tensa_ldmatrix_x4(a_frag[1], sA[st] + swizzle_c4(warp_m_row + 16u + a_row_off, c4_base + a_c4_off));
            uint b_frag0[4], b_frag1[4];
            tensa_ldmatrix_x4(b_frag0, sB[st] + swizzle_c4(warp_n_row + 0u  + b_row_off, c4_base + b_c4_off));
            tensa_ldmatrix_x4(b_frag1, sB[st] + swizzle_c4(warp_n_row + 16u + b_row_off, c4_base + b_c4_off));
            const uint b0[2] = {b_frag0[0], b_frag0[1]};
            const uint b1[2] = {b_frag0[2], b_frag0[3]};
            const uint b2[2] = {b_frag1[0], b_frag1[1]};
            const uint b3[2] = {b_frag1[2], b_frag1[3]};
#pragma unroll
            for (uint mi = 0u; mi < 2u; ++mi) {
                tensa_mma_m16n8k16_bf16(c[mi][0], a_frag[mi], b0, c[mi][0]);
                tensa_mma_m16n8k16_bf16(c[mi][1], a_frag[mi], b1, c[mi][1]);
                tensa_mma_m16n8k16_bf16(c[mi][2], a_frag[mi], b2, c[mi][2]);
                tensa_mma_m16n8k16_bf16(c[mi][3], a_frag[mi], b3, c[mi][3]);
            }
        }

        tensa_cp_async_wait<1>();
        __syncthreads();
        st = (st == 2u) ? 0u : (st + 1u);
    }

    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;
    const bool aligned_pairs = ((n_dim & 1u) == 0u) && ((reinterpret_cast<size_t>(y) & 3u) == 0u);
#pragma unroll
    for (uint im = 0u; im < 2u; ++im) {
        const uint rr0 = row0 + warp_m_row + im * 16u + gid;
        const uint rr1 = rr0 + 8u;
#pragma unroll
        for (uint in_ = 0u; in_ < 4u; ++in_) {
            const uint cb = col0 + warp_n_row + in_ * 8u + tid4 * 2u;
            if (cb + 1u < n_dim) {
                float sc0 = __ldg(scale + cb);
                float sc1 = __ldg(scale + cb + 1u);
                float bv0 = (has_bias != 0u) ? bf16_to_f32(__ldg(bias + cb)) : 0.0f;
                float bv1 = (has_bias != 0u) ? bf16_to_f32(__ldg(bias + cb + 1u)) : 0.0f;
                if (rr0 < m_dim) {
                    uint pk = tensa_f32x2_to_bf16x2(fmaf(c[im][in_][0], sc0, bv0), fmaf(c[im][in_][1], sc1, bv1));
                    bf16_t* dst = y + static_cast<ulong>(rr0) * static_cast<ulong>(n_dim) + cb;
                    if (aligned_pairs) *reinterpret_cast<uint*>(dst) = pk;
                    else { dst[0] = pk & 0xffffu; dst[1] = pk >> 16; }
                }
                if (rr1 < m_dim) {
                    uint pk = tensa_f32x2_to_bf16x2(fmaf(c[im][in_][2], sc0, bv0), fmaf(c[im][in_][3], sc1, bv1));
                    bf16_t* dst = y + static_cast<ulong>(rr1) * static_cast<ulong>(n_dim) + cb;
                    if (aligned_pairs) *reinterpret_cast<uint*>(dst) = pk;
                    else { dst[0] = pk & 0xffffu; dst[1] = pk >> 16; }
                }
            } else if (cb < n_dim) {
                float sc0 = __ldg(scale + cb);
                float bv0 = (has_bias != 0u) ? bf16_to_f32(__ldg(bias + cb)) : 0.0f;
                if (rr0 < m_dim) y[static_cast<ulong>(rr0) * static_cast<ulong>(n_dim) + cb] = f32_to_bf16(fmaf(c[im][in_][0], sc0, bv0));
                if (rr1 < m_dim) y[static_cast<ulong>(rr1) * static_cast<ulong>(n_dim) + cb] = f32_to_bf16(fmaf(c[im][in_][2], sc0, bv0));
            }
        }
    }
#else
    __shared__ ushort sA[BM * BK_PAD];
    __shared__ ushort sB[BN * BK_PAD];
    float acc[8][4];
#pragma unroll
    for (uint dr = 0u; dr < 8u; ++dr) {
        acc[dr][0] = 0.f;
        acc[dr][1] = 0.f;
        acc[dr][2] = 0.f;
        acc[dr][3] = 0.f;
    }

    for (uint k0 = 0u; k0 < k_dim; k0 += BK) {
        const bool full_k = (k0 + BK <= k_dim);
#pragma unroll
        for (uint step = 0u; step < 2u; ++step) {
            const uint idx = step * 128u + tid;
            const uint r = idx >> 2;
            const uint cc = (idx & 3u) << 3;
            load_bf16_8(sA + r * BK_PAD + cc, x, row0 + r, m_dim, k0, cc, k_dim, full_k, x_vec);
            load_int8_8_as_bf16(sB + r * BK_PAD + cc, w, col0 + r, n_dim, k0, cc, k_dim, full_k, w_vec);
        }
        __syncthreads();

        const uint r_base = (tid / 16u) * 8u;
        const uint c_base = (tid % 16u) * 4u;
#pragma unroll
        for (uint kk = 0u; kk < BK; ++kk) {
            const float b0 = bf16_to_f32(sB[(c_base + 0u) * BK_PAD + kk]);
            const float b1 = bf16_to_f32(sB[(c_base + 1u) * BK_PAD + kk]);
            const float b2 = bf16_to_f32(sB[(c_base + 2u) * BK_PAD + kk]);
            const float b3 = bf16_to_f32(sB[(c_base + 3u) * BK_PAD + kk]);
#pragma unroll
            for (uint dr = 0u; dr < 8u; ++dr) {
                const float av = bf16_to_f32(sA[(r_base + dr) * BK_PAD + kk]);
                acc[dr][0] = fmaf(av, b0, acc[dr][0]);
                acc[dr][1] = fmaf(av, b1, acc[dr][1]);
                acc[dr][2] = fmaf(av, b2, acc[dr][2]);
                acc[dr][3] = fmaf(av, b3, acc[dr][3]);
            }
        }
        __syncthreads();
    }

    auto write_elem = [&](uint rr, uint cc, float v) {
        if (rr < m_dim && cc < n_dim) {
            v *= __ldg(scale + cc);
            if (has_bias != 0u) v += bf16_to_f32(__ldg(bias + cc));
            y[static_cast<ulong>(rr) * static_cast<ulong>(n_dim) + static_cast<ulong>(cc)] = f32_to_bf16(v);
        }
    };
    const uint r_base = row0 + (tid / 16u) * 8u;
    const uint c_base = col0 + (tid % 16u) * 4u;
#pragma unroll
    for (uint dr = 0u; dr < 8u; ++dr) {
#pragma unroll
        for (uint dc = 0u; dc < 4u; ++dc) {
            write_elem(r_base + dr, c_base + dc, acc[dr][dc]);
        }
    }
#endif
}

}  // namespace ltx_linear_detail

// ---------------------------------------------------------------------------
// 1. Block-wise Normalized Regular Hadamard Transform (ConvRot)
//    Grid: (k_dim / group_size, m_dim, 1) blocks, Block: (clamp(G/2, 32, 256), 1, 1).
// ---------------------------------------------------------------------------

TENSA_KERNEL fwht_block_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint group_size
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint blk = tgid.x;
    const uint row = tgid.y;
    const uint tid = thread_index_in_threadgroup();
    const uint tg_size = threads_per_threadgroup().x;
    const uint num_blocks = k_dim / group_size;
    if (row >= m_dim || blk >= num_blocks) return;

    __shared__ float buf[1024];

    const ulong base = static_cast<ulong>(row) * static_cast<ulong>(k_dim)
        + static_cast<ulong>(blk) * static_cast<ulong>(group_size);
    for (uint i = tid; i < group_size; i += tg_size) {
        buf[i] = bf16_to_f32(x[base + i]);
    }
    __syncthreads();

    ltx_linear_detail::fwht_shared_inplace(buf, group_size, tid, tg_size);

    const float inv_sqrt = rsqrtf(float(group_size));
    for (uint i = tid; i < group_size; i += tg_size) {
        y[base + i] = f32_to_bf16(buf[i] * inv_sqrt);
    }
}

TENSA_KERNEL gelu_fwht_block_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint group_size
) {
    const uint3 tgid = threadgroup_position_in_grid();
    const uint blk = tgid.x;
    const uint row = tgid.y;
    const uint tid = thread_index_in_threadgroup();
    const uint tg_size = threads_per_threadgroup().x;
    const uint num_blocks = k_dim / group_size;
    if (row >= m_dim || blk >= num_blocks) return;

    __shared__ float buf[1024];
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;

    const ulong base = static_cast<ulong>(row) * static_cast<ulong>(k_dim)
        + static_cast<ulong>(blk) * static_cast<ulong>(group_size);
    for (uint i = tid; i < group_size; i += tg_size) {
        const float v = bf16_to_f32(x[base + i]);
        const float inner = fminf(fmaxf(SQRT_2_OVER_PI * (v + 0.044715f * v * v * v), -15.0f), 15.0f);
        buf[i] = 0.5f * v * (1.0f + tanhf(inner));
    }
    __syncthreads();

    ltx_linear_detail::fwht_shared_inplace(buf, group_size, tid, tg_size);

    const float inv_sqrt = rsqrtf(float(group_size));
    for (uint i = tid; i < group_size; i += tg_size) {
        y[base + i] = f32_to_bf16(buf[i] * inv_sqrt);
    }
}

/// Fused RMSNorm + AdaLN modulation + Block-wise Regular Hadamard Transform (`H_4^{\otimes k}`).
TENSA_KERNEL_BOUNDS(256, 2) rmsnorm_adaln_fwht_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* scale,
    const bf16_t* shift,
    bf16_t* y_rot,
    bf16_t* y_norm,
    uint dim,
    float eps,
    uint group_size,
    uint per_row_mod,
    uint write_norm
) {
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const bf16_t* x_row = x + static_cast<ulong>(row) * static_cast<ulong>(dim);
    bf16_t* yr_row = y_rot + static_cast<ulong>(row) * static_cast<ulong>(dim);
    bf16_t* yn_row = y_norm + static_cast<ulong>(row) * static_cast<ulong>(dim);
    const ulong mod_base = (per_row_mod != 0u) ? static_cast<ulong>(row) * static_cast<ulong>(dim) : 0ull;
    const bf16_t* sc = scale + mod_base;
    const bf16_t* sh = shift + mod_base;

    float sum_sq = 0.0f;
    for (uint d = tid; d < dim; d += 256u) {
        const float v = bf16_to_f32(__ldg(x_row + d));
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);

    __shared__ float sg_sums[8];
    __shared__ float buf[1024];
    if (lane == 0u) sg_sums[sgitg] = sum_sq;
    __syncthreads();

    if (sgitg == 0u) {
        const float v = (lane < 8u) ? sg_sums[lane] : 0.0f;
        const float total = simd_sum(v);
        if (lane == 0u) sg_sums[0] = rsqrtf(total / float(dim) + eps);
    }
    __syncthreads();
    const float inv_rms = sg_sums[0];

    const float inv_sqrt = rsqrtf(float(group_size));
    const uint num_blocks = dim / group_size;

    for (uint blk = 0u; blk < num_blocks; ++blk) {
        const uint base = blk * group_size;
        for (uint i = tid; i < group_size; i += 256u) {
            const uint d = base + i;
            const float out_v = fmaf(bf16_to_f32(__ldg(x_row + d)) * inv_rms, 1.0f + bf16_to_f32(__ldg(sc + d)), bf16_to_f32(__ldg(sh + d)));
            const bf16_t bf_v = f32_to_bf16(out_v);
            if (write_norm != 0u) yn_row[d] = bf_v;
            buf[i] = bf16_to_f32(bf_v);
        }
        __syncthreads();

        ltx_linear_detail::fwht_shared_inplace(buf, group_size, tid, 256u);

        for (uint i = tid; i < group_size; i += 256u) {
            yr_row[base + i] = f32_to_bf16(buf[i] * inv_sqrt);
        }
        __syncthreads();
    }
}

/// Pure affine AdaLN modulation without normalization: `y[r, d] = x[r, d] * (1 + scale[d]) + shift[d]`.
TENSA_KERNEL affine_mod_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const bf16_t* scale,
    const bf16_t* shift,
    bf16_t* y,
    uint num_rows,
    uint dim
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint r = gid.y;
    if (d >= dim || r >= num_rows) return;
    const ulong idx = static_cast<ulong>(r) * static_cast<ulong>(dim) + static_cast<ulong>(d);
    y[idx] = f32_to_bf16(fmaf(
        bf16_to_f32(x[idx]),
        1.0f + bf16_to_f32(scale[d]),
        bf16_to_f32(shift[d])
    ));
}

/// Approximate GELU (tanh approximation matching PyTorch `gelu-approximate`).
TENSA_KERNEL gelu_approx_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    bf16_t* y,
    uint n
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= n) return;
    const float v = bf16_to_f32(x[gid]);
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    const float inner = fminf(fmaxf(SQRT_2_OVER_PI * (v + 0.044715f * v * v * v), -15.0f), 15.0f);
    y[gid] = f32_to_bf16(0.5f * v * (1.0f + tanhf(inner)));
}

/// Embedding table lookup with scaling and zero-fill for out-of-range token IDs.
TENSA_KERNEL embed_lookup_bf16(
    TENSA_GRID_PARAM,
    const uint* token_ids,
    const bf16_t* table,
    bf16_t* out,
    uint seq_len,
    uint dim,
    uint vocab_size,
    float scale
) {
    const uint3 gid = thread_position_in_grid();
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= dim || t >= seq_len) return;
    const uint tok = token_ids[t];
    const float v = (tok < vocab_size)
        ? bf16_to_f32(table[static_cast<ulong>(tok) * static_cast<ulong>(dim) + static_cast<ulong>(d)]) * scale
        : 0.0f;
    out[static_cast<ulong>(t) * static_cast<ulong>(dim) + static_cast<ulong>(d)] = f32_to_bf16(v);
}

/// FeatureExtractorV2 scatter: RMSNorms per token, zeros masked rows, scatters to `[seq_len, dim * num_layers]`.
TENSA_KERNEL scatter_layer_rms_bf16(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const uint* mask,
    bf16_t* out,
    uint dim,
    uint num_layers,
    uint layer_idx,
    float eps
) {
    const uint row = threadgroup_position_in_grid().x;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const uint valid = mask[row];
    const bf16_t* x_row = x + static_cast<ulong>(row) * static_cast<ulong>(dim);
    const ulong out_row_base = static_cast<ulong>(row) * static_cast<ulong>(dim) * static_cast<ulong>(num_layers);

    if (valid == 0u) {
        for (uint d = tid; d < dim; d += 256u) {
            out[out_row_base + static_cast<ulong>(d) * static_cast<ulong>(num_layers) + static_cast<ulong>(layer_idx)] =
                f32_to_bf16(0.0f);
        }
        return;
    }

    float sum_sq = 0.0f;
    for (uint d = tid; d < dim; d += 256u) {
        const float v = bf16_to_f32(__ldg(x_row + d));
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);

    __shared__ float sg_sums[8];
    if (lane == 0u) sg_sums[sgitg] = sum_sq;
    __syncthreads();

    if (sgitg == 0u) {
        const float v = (lane < 8u) ? sg_sums[lane] : 0.0f;
        const float total = simd_sum(v);
        if (lane == 0u) sg_sums[0] = rsqrtf(total / float(dim) + eps);
    }
    __syncthreads();
    const float inv_rms = sg_sums[0];

    for (uint d = tid; d < dim; d += 256u) {
        const float v = bf16_to_f32(__ldg(x_row + d)) * inv_rms;
        out[out_row_base + static_cast<ulong>(d) * static_cast<ulong>(num_layers) + static_cast<ulong>(layer_idx)] =
            f32_to_bf16(v);
    }
}

// ---------------------------------------------------------------------------
// 2. INT8 Rowwise / ConvRot GEMV & GEMM
// ---------------------------------------------------------------------------

TENSA_KERNEL int8_gemv(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const signed char* w,
    const float* scale,
    const bf16_t* bias,
    bf16_t* y,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();
    const uint row = tgid * 4u + sgitg;
    if (row >= n_dim) return;

    const signed char* w_row = w + static_cast<ulong>(row) * static_cast<ulong>(k_dim);
    float acc = 0.0f;

    const uint k4 = k_dim >> 2;
    const bool aligned = ((k_dim & 3u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 7u) == 0u)
        && ((reinterpret_cast<size_t>(w_row) & 3u) == 0u);
    if (aligned) {
        for (uint i = lane; i < k4; i += 32u) {
            const uint base = i << 2;
            const float4 xf = bf16x4_to_f32x4(x + base);
            const uint packed = __ldg(reinterpret_cast<const uint*>(w_row + base));
            const float4 wf = make_float4(
                float(static_cast<signed char>(packed & 0xffu)),
                float(static_cast<signed char>((packed >> 8) & 0xffu)),
                float(static_cast<signed char>((packed >> 16) & 0xffu)),
                float(static_cast<signed char>(packed >> 24))
            );
            acc += tensa_dot4(xf, wf);
        }
    } else {
        for (uint i = lane; i < k_dim; i += 32u) {
            acc = fmaf(bf16_to_f32(__ldg(x + i)), float(__ldg(w_row + i)), acc);
        }
    }

    acc = simd_sum(acc);
    if (lane == 0u) {
        float val = acc * scale[row];
        if (has_bias != 0u) val += bf16_to_f32(bias[row]);
        y[row] = f32_to_bf16(val);
    }
}

TENSA_KERNEL int8_gemm_m3(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const signed char* w,
    const float* scale,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    ltx_linear_detail::int8_gemm_32x32_impl(
        x, w, scale, bias, y, m_dim, k_dim, n_dim, has_bias, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL int8_gemm_nax_32(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const signed char* w,
    const float* scale,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    ltx_linear_detail::int8_gemm_32x32_impl(
        x, w, scale, bias, y, m_dim, k_dim, n_dim, has_bias, threadgroup_position_in_grid()
    );
}

TENSA_KERNEL int8_gemm_nax_64(
    TENSA_GRID_PARAM,
    const bf16_t* x,
    const signed char* w,
    const float* scale,
    const bf16_t* bias,
    bf16_t* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    ltx_linear_detail::int8_gemm_64x64_impl(
        x, w, scale, bias, y, m_dim, k_dim, n_dim, has_bias, threadgroup_position_in_grid()
    );
}
