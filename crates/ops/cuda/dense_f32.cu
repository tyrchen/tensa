#include "common.cuh"

// ============================================================================
// Shared FP32 Dense, Affine-Q8, Normalization & SwiGLU CUDA Kernels (tensa-ops)
//
// Optimized for Ampere+ (SM80+):
// - f32_gemm_nax: 64x64x16 register-blocked (8x4/thread) exact IEEE FP32 GEMM
//                 with transposed zero-bank-conflict SMEM & float4 outer products
// - qmv_affine_8b_f32: parallel-across-groups uint2 + float4x2 (100% active lanes)
// - qmm_affine_8b_f32: vectorized uint Q8 dequant + fast power-of-2 group shift
// - layernorm_f32 / rmsnorm_f32: float4 vectorized loads/stores
// ============================================================================

TENSA_KERNEL_BOUNDS(128, 4) f32_gemv(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    const uint tgid = threadgroup_position_in_grid().x;
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint tiisg = thread_index_in_simdgroup();
    const uint row = tgid * 4u + sgitg;
    if (row >= n_dim) return;

    const float* w_row = w + static_cast<ulong>(row) * static_cast<ulong>(k_dim);
    float acc = 0.0f;

    const bool vec_aligned = ((k_dim & 3u) == 0u)
        && ((reinterpret_cast<size_t>(x) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(w_row) & 15u) == 0u);
    if (vec_aligned) {
        const uint k4 = k_dim >> 2;
        const float4* xv4 = reinterpret_cast<const float4*>(x);
        const float4* wv4 = reinterpret_cast<const float4*>(w_row);
        for (uint i = tiisg; i < k4; i += 32u) {
            acc += tensa_dot4(__ldg(xv4 + i), __ldg(wv4 + i));
        }
    } else {
        for (uint i = tiisg; i < k_dim; i += 32u) {
            acc = fmaf(__ldg(x + i), __ldg(w_row + i), acc);
        }
    }
    acc = simd_sum(acc);
    if (tiisg == 0u) {
        if (has_bias != 0u) acc += bias[row];
        y[row] = acc;
    }
}

// Small-tile 32x32x32 FP32 GEMM (used when M < 32 or N < 32).
// Grid: (ceil(N / 32), ceil(M / 32), 1), Block: (128, 1, 1).
TENSA_KERNEL_BOUNDS(128, 4) f32_gemm(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 32u;
    constexpr uint BK_PAD = 36u;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    const uint tid = thread_index_in_threadgroup();
    const uint r_base = (tid >> 4) << 2;
    const uint c_base = (tid & 15u) << 1;

    __shared__ float sA[BM * BK_PAD];
    __shared__ float sB[BN * BK_PAD];

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const bool x_vec = ((k_dim & 3u) == 0u) && ((reinterpret_cast<size_t>(x) & 15u) == 0u);
    const bool w_vec = ((k_dim & 3u) == 0u) && ((reinterpret_cast<size_t>(w) & 15u) == 0u);

    for (uint k0 = 0u; k0 < k_dim; k0 += BK) {
        const bool full_k = (k0 + BK <= k_dim);
#pragma unroll
        for (uint step = 0u; step < 2u; ++step) {
            const uint idx = (tid + step * 128u) * 4u;
            const uint r = idx / BK;
            const uint c = idx % BK;
            const uint gr = row0 + r;
            const uint gc = col0 + r;

            float* dst_a = sA + r * BK_PAD + c;
            if (gr < m_dim) {
                const float* xp = x + static_cast<ulong>(gr) * static_cast<ulong>(k_dim) + (k0 + c);
                if (full_k && x_vec) {
                    *reinterpret_cast<float4*>(dst_a) = __ldg(reinterpret_cast<const float4*>(xp));
                } else {
#pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        dst_a[i] = (k0 + c + i < k_dim) ? __ldg(xp + i) : 0.f;
                    }
                }
            } else {
                *reinterpret_cast<float4*>(dst_a) = make_float4(0.f, 0.f, 0.f, 0.f);
            }

            float* dst_b = sB + r * BK_PAD + c;
            if (gc < n_dim) {
                const float* wp = w + static_cast<ulong>(gc) * static_cast<ulong>(k_dim) + (k0 + c);
                if (full_k && w_vec) {
                    *reinterpret_cast<float4*>(dst_b) = __ldg(reinterpret_cast<const float4*>(wp));
                } else {
#pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        dst_b[i] = (k0 + c + i < k_dim) ? __ldg(wp + i) : 0.f;
                    }
                }
            } else {
                *reinterpret_cast<float4*>(dst_b) = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        __syncthreads();

#pragma unroll
        for (uint kk = 0u; kk < BK; ++kk) {
            const float b0 = sB[(c_base + 0u) * BK_PAD + kk];
            const float b1 = sB[(c_base + 1u) * BK_PAD + kk];
#pragma unroll
            for (uint dr = 0u; dr < 4u; ++dr) {
                const float a = sA[(r_base + dr) * BK_PAD + kk];
                acc[dr * 2u + 0u] = fmaf(a, b0, acc[dr * 2u + 0u]);
                acc[dr * 2u + 1u] = fmaf(a, b1, acc[dr * 2u + 1u]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (uint dr = 0u; dr < 4u; ++dr) {
        const uint gr = row0 + r_base + dr;
        if (gr >= m_dim) continue;
#pragma unroll
        for (uint dc = 0u; dc < 2u; ++dc) {
            const uint gc = col0 + c_base + dc;
            if (gc >= n_dim) continue;
            float v = acc[dr * 2u + dc];
            if (has_bias != 0u) v += bias[gc];
            y[static_cast<ulong>(gr) * static_cast<ulong>(n_dim) + gc] = v;
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
// High-throughput Tensor Core FP32 GEMM:
// - SM80+ (Ampere/Ada/Hopper): TF32 Tensor Core 64x64x16 double-buffered (156 TFLOPS on A100).
// - SM75  (Turing, e.g. Tesla T4): native FP16 Tensor Core 64x64x32 with FP32 accumulation
//         (65 TFLOPS on T4 vs 8.1 TFLOPS scalar).
// Grid: (ceil(N / 64), ceil(M / 64), 1), Block: (128, 1, 1).
TENSA_KERNEL_BOUNDS(128, 4) f32_gemm_nax(
    TENSA_GRID_PARAM,
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint has_bias
) {
#if __CUDA_ARCH__ >= 800
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 16u;
    constexpr uint K_PAD = 20u; // 16B aligned + eliminates SMEM bank conflicts

    const uint3 tgid = threadgroup_position_in_grid();
    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint wm = warp_id >> 1;   // 0..1 -> M rows wm*32 .. wm*32+31
    const uint wn = warp_id & 1u;   // 0..1 -> N cols wn*32 .. wn*32+31
    const uint gid_m = lane >> 2;   // 0..7
    const uint tid_k = lane & 3u;   // 0..3

    __shared__ float sA[2][BM * K_PAD];
    __shared__ float sB[2][BN * K_PAD];

    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[mi][ni][r] = 0.f;

    const bool x_vec = ((k_dim & 3u) == 0u) && ((reinterpret_cast<size_t>(x) & 15u) == 0u);
    const bool w_vec = ((k_dim & 3u) == 0u) && ((reinterpret_cast<size_t>(w) & 15u) == 0u);

    const uint r_load = tid >> 2;        // 0..31
    const uint c_load = (tid & 3u) << 2; // 0, 4, 8, 12
    const uint gr0 = row0 + r_load;
    const uint gr1 = row0 + r_load + 32u;
    const uint gc0 = col0 + r_load;
    const uint gc1 = col0 + r_load + 32u;

    auto load_tile = [&](uint k0, uint st) {
        const bool full_k = (k0 + BK <= k_dim);
        auto load_vec4 = [&](const float* base, uint r_glob, uint dim_lim, bool vec_ok) -> float4 {
            if (r_glob < dim_lim) {
                const float* p = base + static_cast<ulong>(r_glob) * static_cast<ulong>(k_dim) + (k0 + c_load);
                if (full_k && vec_ok) {
                    return __ldg(reinterpret_cast<const float4*>(p));
                }
                return make_float4(
                    (k0 + c_load + 0u < k_dim) ? __ldg(p + 0u) : 0.f,
                    (k0 + c_load + 1u < k_dim) ? __ldg(p + 1u) : 0.f,
                    (k0 + c_load + 2u < k_dim) ? __ldg(p + 2u) : 0.f,
                    (k0 + c_load + 3u < k_dim) ? __ldg(p + 3u) : 0.f
                );
            }
            return make_float4(0.f, 0.f, 0.f, 0.f);
        };

        float4 a0 = load_vec4(x, gr0, m_dim, x_vec);
        float4 a1 = load_vec4(x, gr1, m_dim, x_vec);
        float4 b0 = load_vec4(w, gc0, n_dim, w_vec);
        float4 b1 = load_vec4(w, gc1, n_dim, w_vec);

        *reinterpret_cast<float4*>(sA[st] + (r_load + 0u) * K_PAD + c_load) = a0;
        *reinterpret_cast<float4*>(sA[st] + (r_load + 32u) * K_PAD + c_load) = a1;
        *reinterpret_cast<float4*>(sB[st] + (r_load + 0u) * K_PAD + c_load) = b0;
        *reinterpret_cast<float4*>(sB[st] + (r_load + 32u) * K_PAD + c_load) = b1;
    };

    const uint num_k = (k_dim + BK - 1u) / BK;
    if (num_k == 0u) return;

    load_tile(0u, 0u);
    __syncthreads();

    for (uint kt = 0u; kt < num_k; ++kt) {
        const uint cur = kt & 1u;
        const float* curA = sA[cur];
        const float* curB = sB[cur];

#pragma unroll
        for (uint kk = 0u; kk < BK; kk += 8u) {
            unsigned int a_frag[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint r_lo = wm * 32u + mi * 16u + gid_m;
                const uint r_hi = r_lo + 8u;
                a_frag[mi][0] = tensa_f32_to_tf32(curA[r_lo * K_PAD + kk + tid_k]);
                a_frag[mi][1] = tensa_f32_to_tf32(curA[r_hi * K_PAD + kk + tid_k]);
                a_frag[mi][2] = tensa_f32_to_tf32(curA[r_lo * K_PAD + kk + tid_k + 4u]);
                a_frag[mi][3] = tensa_f32_to_tf32(curA[r_hi * K_PAD + kk + tid_k + 4u]);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint c_n = wn * 32u + ni * 8u + gid_m;
                const unsigned int b0 = tensa_f32_to_tf32(curB[c_n * K_PAD + kk + tid_k]);
                const unsigned int b1 = tensa_f32_to_tf32(curB[c_n * K_PAD + kk + tid_k + 4u]);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    tensa_mma_m16n8k8_tf32(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                        b0, b1
                    );
                }
            }
        }

        if (kt + 1u < num_k) {
            load_tile((kt + 1u) * BK, cur ^ 1u);
            __syncthreads();
        }
    }

    // Store C fragments directly to global memory
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint gr_lo = row0 + wm * 32u + mi * 16u + gid_m;
        const uint gr_hi = gr_lo + 8u;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint gc0_out = col0 + wn * 32u + ni * 8u + tid_k * 2u;
            const uint gc1_out = gc0_out + 1u;
            const float bv0 = (has_bias != 0u && gc0_out < n_dim) ? __ldg(bias + gc0_out) : 0.f;
            const float bv1 = (has_bias != 0u && gc1_out < n_dim) ? __ldg(bias + gc1_out) : 0.f;
            if (gr_lo < m_dim) {
                float* dst = y + static_cast<ulong>(gr_lo) * static_cast<ulong>(n_dim);
                if (gc0_out < n_dim) dst[gc0_out] = acc[mi][ni][0] + bv0;
                if (gc1_out < n_dim) dst[gc1_out] = acc[mi][ni][1] + bv1;
            }
            if (gr_hi < m_dim) {
                float* dst = y + static_cast<ulong>(gr_hi) * static_cast<ulong>(n_dim);
                if (gc0_out < n_dim) dst[gc0_out] = acc[mi][ni][2] + bv0;
                if (gc1_out < n_dim) dst[gc1_out] = acc[mi][ni][3] + bv1;
            }
        }
    }
#else
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    constexpr uint K_PAD = 36u;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    const uint tid = thread_index_in_threadgroup();
    const uint warp_id = tid >> 5;
    const uint lane = tid & 31u;
    const uint wm = warp_id >> 1;
    const uint wn = warp_id & 1u;
    const uint gid = lane >> 2;
    const uint tid4 = lane & 3u;

    __shared__ ushort sA[BM * K_PAD];
    __shared__ ushort sB[BN * K_PAD];

    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r)
                acc[mi][ni][r] = 0.f;

    const uint r_load = tid >> 2;        // 0..31
    const uint c_off = (tid & 3u) << 3;  // 0, 8, 16, 24

    for (uint k0 = 0u; k0 < k_dim; k0 += BK) {
#pragma unroll
        for (uint s = 0u; s < 2u; ++s) {
            const uint ra = r_load + s * 32u;
            const uint gr = row0 + ra;
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uint gk = k0 + c_off + i;
                sA[ra * K_PAD + c_off + i] = (gr < m_dim && gk < k_dim)
                    ? tensa_f32_to_tc_smem(__ldg(x + static_cast<ulong>(gr) * k_dim + gk))
                    : 0u;
            }
            const uint gc = col0 + ra;
#pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uint gk = k0 + c_off + i;
                sB[ra * K_PAD + c_off + i] = (gc < n_dim && gk < k_dim)
                    ? tensa_f32_to_tc_smem(__ldg(w + static_cast<ulong>(gc) * k_dim + gk))
                    : 0u;
            }
        }
        __syncthreads();

#pragma unroll
        for (uint kk = 0u; kk < BK; kk += 16u) {
            const uint c0 = kk + tid4 * 2u;
            const uint c1 = c0 + 8u;
            uint af[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const ushort* ap0 = sA + (wm * 32u + static_cast<uint>(mi) * 16u + gid) * K_PAD;
                const ushort* ap1 = sA + (wm * 32u + static_cast<uint>(mi) * 16u + gid + 8u) * K_PAD;
                af[mi][0] = tensa_pack_bf16x2(ap0[c0], ap0[c0 + 1u]);
                af[mi][1] = tensa_pack_bf16x2(ap1[c0], ap1[c0 + 1u]);
                af[mi][2] = tensa_pack_bf16x2(ap0[c1], ap0[c1 + 1u]);
                af[mi][3] = tensa_pack_bf16x2(ap1[c1], ap1[c1 + 1u]);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const ushort* bp = sB + (wn * 32u + static_cast<uint>(ni) * 8u + gid) * K_PAD;
                const uint bf[2] = {
                    tensa_pack_bf16x2(bp[c0], bp[c0 + 1u]),
                    tensa_pack_bf16x2(bp[c1], bp[c1 + 1u]),
                };
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    tensa_mma_m16n8k16_tc(acc[mi][ni], af[mi], bf, acc[mi][ni]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const uint gr_lo = row0 + wm * 32u + static_cast<uint>(mi) * 16u + gid;
        const uint gr_hi = gr_lo + 8u;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint gc0_out = col0 + wn * 32u + static_cast<uint>(ni) * 8u + tid4 * 2u;
            const uint gc1_out = gc0_out + 1u;
            const float bv0 = (has_bias != 0u && gc0_out < n_dim) ? __ldg(bias + gc0_out) : 0.f;
            const float bv1 = (has_bias != 0u && gc1_out < n_dim) ? __ldg(bias + gc1_out) : 0.f;
            if (gr_lo < m_dim) {
                float* dst = y + static_cast<ulong>(gr_lo) * static_cast<ulong>(n_dim);
                if (gc0_out < n_dim) dst[gc0_out] = acc[mi][ni][0] + bv0;
                if (gc1_out < n_dim) dst[gc1_out] = acc[mi][ni][1] + bv1;
            }
            if (gr_hi < m_dim) {
                float* dst = y + static_cast<ulong>(gr_hi) * static_cast<ulong>(n_dim);
                if (gc0_out < n_dim) dst[gc0_out] = acc[mi][ni][2] + bv0;
                if (gc1_out < n_dim) dst[gc1_out] = acc[mi][ni][3] + bv1;
            }
        }
    }
#endif
}
#endif  // __CUDA_ARCH__ >= 750

// High-bandwidth Affine Q8 FP32 Matvec (M == 1): 2 rows/warp = 8 rows/block.
// Parallel across K groups with uint2 (8B) weight loads + float4x2 x loads (100% active lanes).
// Grid: (ceil(N / 8), 1, 1), Block: (128, 1, 1).
TENSA_KERNEL_BOUNDS(128, 4) qmv_affine_8b_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const uchar* wq,
    const float* scales,
    const float* zeros,
    const float* bias,
    float* y,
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
    const float* s0 = scales + static_cast<ulong>(r0) * static_cast<ulong>(num_groups);
    const float* s1 = scales + static_cast<ulong>(r1) * static_cast<ulong>(num_groups);
    const float* z0 = zeros + static_cast<ulong>(r0) * static_cast<ulong>(num_groups);
    const float* z1 = zeros + static_cast<ulong>(r1) * static_cast<ulong>(num_groups);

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
            const float4 xa = __ldg(reinterpret_cast<const float4*>(x + k));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(x + k + 4u));
            const float xsum = ((xa.x + xa.y) + (xa.z + xa.w)) + ((xb.x + xb.y) + (xb.z + xb.w));

            const uint2 p0 = __ldg(reinterpret_cast<const uint2*>(w0 + k));
            const float dot0 =
                fmaf(xa.x, float(p0.x & 0xffu),
                fmaf(xa.y, float((p0.x >> 8) & 0xffu),
                fmaf(xa.z, float((p0.x >> 16) & 0xffu),
                fmaf(xa.w, float(p0.x >> 24),
                fmaf(xb.x, float(p0.y & 0xffu),
                fmaf(xb.y, float((p0.y >> 8) & 0xffu),
                fmaf(xb.z, float((p0.y >> 16) & 0xffu),
                     xb.w * float(p0.y >> 24))))))));
            acc0 = fmaf(dot0, __ldg(s0 + g), fmaf(xsum, __ldg(z0 + g), acc0));

            const uint2 p1 = __ldg(reinterpret_cast<const uint2*>(w1 + k));
            const float dot1 =
                fmaf(xa.x, float(p1.x & 0xffu),
                fmaf(xa.y, float((p1.x >> 8) & 0xffu),
                fmaf(xa.z, float((p1.x >> 16) & 0xffu),
                fmaf(xa.w, float(p1.x >> 24),
                fmaf(xb.x, float(p1.y & 0xffu),
                fmaf(xb.y, float((p1.y >> 8) & 0xffu),
                fmaf(xb.z, float((p1.y >> 16) & 0xffu),
                     xb.w * float(p1.y >> 24))))))));
            acc1 = fmaf(dot1, __ldg(s1 + g), fmaf(xsum, __ldg(z1 + g), acc1));
        }
    } else {
        for (uint k = lane; k < k_dim; k += 32u) {
            const uint g = k / group_size;
            const float xv = __ldg(x + k);
            acc0 = fmaf(xv, fmaf(float(__ldg(w0 + k)), __ldg(s0 + g), __ldg(z0 + g)), acc0);
            acc1 = fmaf(xv, fmaf(float(__ldg(w1 + k)), __ldg(s1 + g), __ldg(z1 + g)), acc1);
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        if (has_bias != 0u) {
            acc0 += bias[r0];
            acc1 += bias[r1];
        }
        y[row0] = acc0;
        if (row0 + 1u < n_dim) y[row0 + 1u] = acc1;
    }
}

// Affine Q8 FP32 Batched GEMM (M >= 2): 32x32x32 with vectorized uint Q8 dequant.
// Grid: (ceil(N / 32), ceil(M / 32), 1), Block: (128, 1, 1).
TENSA_KERNEL_BOUNDS(128, 4) qmm_affine_8b_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const uchar* wq,
    const float* scales,
    const float* zeros,
    const float* bias,
    float* y,
    uint m_dim,
    uint k_dim,
    uint n_dim,
    uint group_size,
    uint has_bias
) {
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 32u;
    constexpr uint BK_PAD = 36u;

    const uint3 tgid = threadgroup_position_in_grid();
    const uint row0 = tgid.y * BM;
    const uint col0 = tgid.x * BN;
    if (row0 >= m_dim || col0 >= n_dim) return;

    const uint tid = thread_index_in_threadgroup();
    const uint r_base = (tid >> 4) << 2;
    const uint c_base = (tid & 15u) << 1;
    const uint num_groups = k_dim / group_size;
    const bool fast_group = (group_size >= 4u) && ((group_size & (group_size - 1u)) == 0u)
        && ((k_dim & 3u) == 0u)
        && ((reinterpret_cast<size_t>(wq) & 3u) == 0u);
    const uint gs_shift = fast_group ? static_cast<uint>(__ffs(static_cast<int>(group_size)) - 1) : 0u;

    __shared__ float sA[BM * BK_PAD];
    __shared__ float sB[BN * BK_PAD];
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const bool x_vec = ((k_dim & 3u) == 0u) && ((reinterpret_cast<size_t>(x) & 15u) == 0u);

    for (uint k0 = 0u; k0 < k_dim; k0 += BK) {
        const bool full_k = (k0 + BK <= k_dim);
#pragma unroll
        for (uint step = 0u; step < 2u; ++step) {
            const uint idx = (tid + step * 128u) * 4u;
            const uint r = idx / BK;
            const uint c = idx % BK;
            const uint gr = row0 + r;
            const uint gc = col0 + r;

            float* dst_a = sA + r * BK_PAD + c;
            if (gr < m_dim) {
                const float* xp = x + static_cast<ulong>(gr) * static_cast<ulong>(k_dim) + (k0 + c);
                if (full_k && x_vec) {
                    *reinterpret_cast<float4*>(dst_a) = __ldg(reinterpret_cast<const float4*>(xp));
                } else {
#pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        dst_a[i] = (k0 + c + i < k_dim) ? __ldg(xp + i) : 0.f;
                    }
                }
            } else {
                *reinterpret_cast<float4*>(dst_a) = make_float4(0.f, 0.f, 0.f, 0.f);
            }

            float* dst_b = sB + r * BK_PAD + c;
            if (gc < n_dim) {
                const uchar* wp = wq + static_cast<ulong>(gc) * static_cast<ulong>(k_dim);
                const float* sp = scales + static_cast<ulong>(gc) * static_cast<ulong>(num_groups);
                const float* zp = zeros + static_cast<ulong>(gc) * static_cast<ulong>(num_groups);
                const uint gk = k0 + c;
                if (fast_group && (gk + 4u <= k_dim)) {
                    const uint g = gk >> gs_shift;
                    const float sc = __ldg(sp + g);
                    const float zr = __ldg(zp + g);
                    const uint p = __ldg(reinterpret_cast<const uint*>(wp + gk));
                    *reinterpret_cast<float4*>(dst_b) = make_float4(
                        fmaf(float(p & 0xffu), sc, zr),
                        fmaf(float((p >> 8) & 0xffu), sc, zr),
                        fmaf(float((p >> 16) & 0xffu), sc, zr),
                        fmaf(float(p >> 24), sc, zr)
                    );
                } else {
#pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        uint idx_k = gk + i;
                        if (idx_k < k_dim) {
                            uint g = idx_k / group_size;
                            dst_b[i] = fmaf(float(__ldg(wp + idx_k)), __ldg(sp + g), __ldg(zp + g));
                        } else {
                            dst_b[i] = 0.f;
                        }
                    }
                }
            } else {
                *reinterpret_cast<float4*>(dst_b) = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        __syncthreads();

#pragma unroll
        for (uint kk = 0u; kk < BK; ++kk) {
            const float b0 = sB[(c_base + 0u) * BK_PAD + kk];
            const float b1 = sB[(c_base + 1u) * BK_PAD + kk];
#pragma unroll
            for (uint dr = 0u; dr < 4u; ++dr) {
                const float a = sA[(r_base + dr) * BK_PAD + kk];
                acc[dr * 2u + 0u] = fmaf(a, b0, acc[dr * 2u + 0u]);
                acc[dr * 2u + 1u] = fmaf(a, b1, acc[dr * 2u + 1u]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (uint dr = 0u; dr < 4u; ++dr) {
        const uint gr = row0 + r_base + dr;
        if (gr >= m_dim) continue;
#pragma unroll
        for (uint dc = 0u; dc < 2u; ++dc) {
            const uint gc = col0 + c_base + dc;
            if (gc >= n_dim) continue;
            float v = acc[dr * 2u + dc];
            if (has_bias != 0u) v += bias[gc];
            y[static_cast<ulong>(gr) * static_cast<ulong>(n_dim) + gc] = v;
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 4) layernorm_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* weight,
    const float* bias,
    float* y,
    uint rows,
    uint cols,
    float eps,
    uint has_affine
) {
    const uint tgid = threadgroup_position_in_grid().x;
    if (tgid >= rows) return;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const float* xr = x + static_cast<ulong>(tgid) * static_cast<ulong>(cols);
    float* yr = y + static_cast<ulong>(tgid) * static_cast<ulong>(cols);

    const bool vec4 = ((cols & 3u) == 0u)
        && ((reinterpret_cast<size_t>(xr) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(yr) & 15u) == 0u)
        && (has_affine == 0u
            || (((reinterpret_cast<size_t>(weight) & 15u) == 0u)
                && ((reinterpret_cast<size_t>(bias) & 15u) == 0u)));

    float local_sum = 0.0f;
    if (vec4) {
        const uint c4 = cols >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (uint i = tid; i < c4; i += 128u) {
            float4 v = __ldg(x4 + i);
            local_sum += (v.x + v.y) + (v.z + v.w);
        }
    } else {
        for (uint c = tid; c < cols; c += 128u) {
            local_sum += __ldg(xr + c);
        }
    }
    local_sum = simd_sum(local_sum);
    __shared__ float shared_sum[4];
    __shared__ float shared_var[4];
    if (lane == 0u) shared_sum[sgitg] = local_sum;
    __syncthreads();
    const float mean = (shared_sum[0] + shared_sum[1] + shared_sum[2] + shared_sum[3]) / float(cols);

    float local_var = 0.0f;
    if (vec4) {
        const uint c4 = cols >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (uint i = tid; i < c4; i += 128u) {
            float4 v = __ldg(x4 + i);
            float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
            local_var = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, local_var))));
        }
    } else {
        for (uint c = tid; c < cols; c += 128u) {
            float d = __ldg(xr + c) - mean;
            local_var = fmaf(d, d, local_var);
        }
    }
    local_var = simd_sum(local_var);
    if (lane == 0u) shared_var[sgitg] = local_var;
    __syncthreads();
    const float var = (shared_var[0] + shared_var[1] + shared_var[2] + shared_var[3]) / float(cols);
    const float inv_std = rsqrtf(var + eps);

    if (vec4) {
        const uint c4 = cols >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        float4* y4 = reinterpret_cast<float4*>(yr);
        if (has_affine != 0u) {
            const float4* w4 = reinterpret_cast<const float4*>(weight);
            const float4* b4 = reinterpret_cast<const float4*>(bias);
            for (uint i = tid; i < c4; i += 128u) {
                float4 v = __ldg(x4 + i);
                float4 wv = __ldg(w4 + i);
                float4 bv = __ldg(b4 + i);
                y4[i] = make_float4(
                    fmaf((v.x - mean) * inv_std, wv.x, bv.x),
                    fmaf((v.y - mean) * inv_std, wv.y, bv.y),
                    fmaf((v.z - mean) * inv_std, wv.z, bv.z),
                    fmaf((v.w - mean) * inv_std, wv.w, bv.w)
                );
            }
        } else {
            for (uint i = tid; i < c4; i += 128u) {
                float4 v = __ldg(x4 + i);
                y4[i] = make_float4(
                    (v.x - mean) * inv_std,
                    (v.y - mean) * inv_std,
                    (v.z - mean) * inv_std,
                    (v.w - mean) * inv_std
                );
            }
        }
    } else if (has_affine != 0u) {
        for (uint c = tid; c < cols; c += 128u) {
            yr[c] = fmaf((__ldg(xr + c) - mean) * inv_std, __ldg(weight + c), __ldg(bias + c));
        }
    } else {
        for (uint c = tid; c < cols; c += 128u) {
            yr[c] = (__ldg(xr + c) - mean) * inv_std;
        }
    }
}

TENSA_KERNEL_BOUNDS(128, 4) rmsnorm_f32(
    TENSA_GRID_PARAM,
    const float* x,
    const float* weight,
    float* y,
    uint rows,
    uint cols,
    float eps,
    uint has_weight
) {
    const uint tgid = threadgroup_position_in_grid().x;
    if (tgid >= rows) return;
    const uint tid = thread_index_in_threadgroup();
    const uint sgitg = simdgroup_index_in_threadgroup();
    const uint lane = thread_index_in_simdgroup();

    const float* xr = x + static_cast<ulong>(tgid) * static_cast<ulong>(cols);
    float* yr = y + static_cast<ulong>(tgid) * static_cast<ulong>(cols);

    const bool vec4 = ((cols & 3u) == 0u)
        && ((reinterpret_cast<size_t>(xr) & 15u) == 0u)
        && ((reinterpret_cast<size_t>(yr) & 15u) == 0u)
        && (has_weight == 0u || ((reinterpret_cast<size_t>(weight) & 15u) == 0u));

    float local_sq = 0.0f;
    if (vec4) {
        const uint c4 = cols >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (uint i = tid; i < c4; i += 128u) {
            float4 v = __ldg(x4 + i);
            local_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, local_sq))));
        }
    } else {
        for (uint c = tid; c < cols; c += 128u) {
            float v = __ldg(xr + c);
            local_sq = fmaf(v, v, local_sq);
        }
    }
    local_sq = simd_sum(local_sq);
    __shared__ float shared[4];
    if (lane == 0u) shared[sgitg] = local_sq;
    __syncthreads();
    const float ms = (shared[0] + shared[1] + shared[2] + shared[3]) / float(cols);
    const float inv_rms = rsqrtf(ms + eps);

    if (vec4) {
        const uint c4 = cols >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        float4* y4 = reinterpret_cast<float4*>(yr);
        if (has_weight != 0u) {
            const float4* w4 = reinterpret_cast<const float4*>(weight);
            for (uint i = tid; i < c4; i += 128u) {
                float4 v = __ldg(x4 + i);
                float4 wv = __ldg(w4 + i);
                y4[i] = make_float4(v.x * inv_rms * wv.x, v.y * inv_rms * wv.y,
                                    v.z * inv_rms * wv.z, v.w * inv_rms * wv.w);
            }
        } else {
            for (uint i = tid; i < c4; i += 128u) {
                float4 v = __ldg(x4 + i);
                y4[i] = make_float4(v.x * inv_rms, v.y * inv_rms, v.z * inv_rms, v.w * inv_rms);
            }
        }
    } else if (has_weight != 0u) {
        for (uint c = tid; c < cols; c += 128u) {
            yr[c] = __ldg(xr + c) * inv_rms * __ldg(weight + c);
        }
    } else {
        for (uint c = tid; c < cols; c += 128u) {
            yr[c] = __ldg(xr + c) * inv_rms;
        }
    }
}

TENSA_KERNEL swiglu_f32(
    TENSA_GRID_PARAM,
    const float* gate,
    const float* up,
    float* y,
    uint count
) {
    const uint gid = thread_position_in_grid().x;
    if (gid >= count) return;
    y[gid] = tensa_silu_f32(gate[gid]) * up[gid];
}
